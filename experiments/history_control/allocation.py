"""Retrospective fixed-batch planning check. No fitting or GPU work."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ..prefix_memory.metrics import paired
from . import report

BATCH = 16
EXTEND = 5


def choose(low, k=EXTEND):
    """Continue the k lowest scalar values per independent model and native batch."""
    if (low.ndim != 3 or low.shape[-1] % BATCH or not 0 <= k <= BATCH
            or not np.isfinite(low).all()):
        raise ValueError("use finite solver x reader x layout scores in whole batches of 16")
    scores = low.reshape(-1, BATCH)
    mask = np.zeros_like(scores, dtype=bool)
    ids = scores.argsort(axis=1, kind="stable")[:, :k]
    np.put_along_axis(mask, ids, True, axis=1)
    return mask.reshape(low.shape)


def planning_scores(first_scores, first_energy, chosen):
    # No full-bank duplicate mask. Scores for each individual reader are per candidate.
    if (chosen.ndim != 2 or chosen.shape[1] != 4 or first_scores.shape != (*chosen.shape, 8)
            or first_energy.shape != (len(chosen), 8) or chosen.dtype != np.uint8 or not chosen.size
            or chosen.max() >= 8 or not np.isfinite(first_scores).all() or not np.isfinite(first_energy).all()):
        raise ValueError("use only the first eight hypotheses and standalone short choices")
    value = np.take_along_axis(first_scores, chosen[:, :, None], axis=2)[:, :, 0]
    energy = -first_energy.min(1, keepdims=True)
    return value, np.broadcast_to(energy, value.shape)


def extract(root):
    """Use only the original hash-verified selection arrays, with no reference data."""
    receipt = report.read(report.EVIDENCE / "report.json")
    out = []
    for s in receipt["solver_seeds"]:
        parts = []
        for part in ("first", "last"):
            job = receipt["testing_jobs"][f"{s}_{part}"]
            source = root / job / "selections.npz"
            meta = report.read(report.JOBS / job / "score.json")
            if report.sha(source) != meta["selections_sha"] or meta["batch"] != BATCH:
                raise ValueError("source mismatch")
            with np.load(source, allow_pickle=False) as saved:
                step = len(report.READERS)
                scores = saved["rank"][:, report.READERS.index("private")::step, :8]
                parts.append(planning_scores(scores, saved["e"][:, :8], saved["short"]))
        out.append([np.concatenate(v) for v in zip(*parts, strict=True)])
    return {key: choose(np.stack(values).transpose(0, 2, 1))
            for key, values in zip(("reader", "energy"), zip(*out, strict=True), strict=True)}


def contrast(a, b):
    # Decisions compete for the same slots. Bootstrap 1,024 *batches*, pairing every fit.
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError("unaligned arrays")
    arrays = [d.reshape(-1, a.shape[-1] // BATCH, BATCH).mean(2) for d in (a, b)]
    result = paired(*arrays)
    return dict(change_pp=result["change_pp"], low_pp=result["low_pp"], high_pp=result["high_pp"],
                by_fit_pp=result["by_fit_pp"], wins=int((a > b).sum()), losses=int((a < b).sum()))


def analyze(masks):
    base = report.read(report.EVIDENCE / "report.json")
    if report.report() != base:
        raise ValueError("locked report mismatch")
    vals = []
    for s in base["solver_seeds"]:
        pieces = []
        for part in ("first", "last"):
            job = base["testing_jobs"][f"{s}_{part}"]
            with np.load(report.JOBS / job / "groups.npz", allow_pickle=False) as data:
                j = report.READERS.index("private")
                pieces.append((data["strict"], data["exact"], data["short"],
                               data["full"][:, j::len(report.READERS)]))
        vals.append([np.concatenate(pair) for pair in zip(*pieces, strict=True)])
    strict, exact, short, full = [np.stack(column) for column in zip(*vals, strict=True)]
    count = len(base["reader_seeds"])
    if set(masks) != {"reader", "energy"} or any(
            x.dtype != np.bool_ or x.shape != (2, count, 16384) or
            not (x.reshape(-1, BATCH).sum(1) == EXTEND).all() for x in masks.values()):
        raise ValueError("invalid or unbalanced routing decisions")
    work = 8 * (42 + (168 - 42) * EXTEND / BATCH)
    result = dict(setting="Exploratory reuse of completed layouts. No deployment timing.",
                  solvers=base["solver_seeds"], readers=base["reader_seeds"],
                  batch=BATCH, continued=EXTEND, solver_descents_per_layout=work,
                  relative_work=work / (8 * 168), layout_batches=16384 // BATCH,
                  routing_sha={k: hashlib.sha256(m.tobytes()).hexdigest() for k, m in masks.items()})
    for metric, labels in (("strict", strict), ("exact", exact)):
        early, late = [np.take_along_axis(labels, z, 2).transpose(0, 2, 1) for z in (short, full)]
        available = np.broadcast_to(labels[:, None, :, :16].any(3), early.shape)
        picked = {k: np.where(mask, late, early) for k, mask in masks.items()}
        expected = early.mean() + (late.mean() - early.mean()) * EXTEND / BATCH
        result[metric] = dict(
            pct={k: 100 * float(v.mean()) for k, v in
                 dict(short=early, full=late, ceiling_84=available, random_expected=expected, **picked).items()},
            full_vs_short=contrast(late, early),
            reader_vs_short=contrast(picked["reader"], early),
            reader_vs_full=contrast(picked["reader"], late),
            reader_vs_energy=contrast(picked["reader"], picked["energy"]),
            reader_vs_84_ceiling=contrast(picked["reader"], available),
            energy_vs_short=contrast(picked["energy"], early))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private", type=Path, help="optionally reconstruct both masks from selections.npz files")
    p.add_argument("--routes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.private:
        np.savez_compressed(args.routes, **extract(args.private))
    with np.load(args.routes, allow_pickle=False) as f:
        summary = analyze(dict(f))
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
