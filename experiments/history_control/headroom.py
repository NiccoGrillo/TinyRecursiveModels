"""Descriptive bounds from saved decisions, never an input to a deployed solver."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from . import report


def coverage(valid):
    """Time-major 8 × 3. Treat each frozen solver and layout once, regardless of readers."""
    if valid.ndim != 3 or valid.shape[2] != 24 or valid.dtype != np.bool_:
        raise ValueError("use time-major strict flags, solver x layout x 24")
    early, middle, late = np.split(valid, 3, axis=2)
    first, fresh = np.split(early, 2, axis=2)
    prefix = first.any(2)
    extra = middle[:, :, :4]
    deeper = extra.any(2)
    wider = fresh.any(2)
    initial = early.any(2)
    by84 = initial | middle.any(2)
    all_seen = by84 | late.any(2)

    def counts(mask):
        return dict(total=int(mask.sum()), by_solver=mask.sum(1).tolist(),
                    pct=100 * float(mask.mean()))

    # Four continuing attempts or four fresh starts or a fixed mixture. Keep the
    # whole first group at 42. A hindsight upper bound sees both possible endings.
    mixtures = {}
    for k in range(5):
        # Average all fixed subsets at a given width. A lucky lane order can
        # otherwise make a mixture look better than either endpoint.
        hits = np.zeros_like(prefix, dtype=np.int16)
        n = 0
        for extend in combinations(range(4), k):
            for start in combinations(range(4), 4 - k):
                hits += prefix | extra[:, :, list(extend)].any(2) | fresh[:, :, list(start)].any(2)
                n += 1
        mixtures[str(k)] = dict(subsets=n, hits=int(hits.sum()),
                                by_solver_pct=(100 * hits.mean(1) / n).tolist(),
                                pct=100 * float(hits.mean()) / n)
    return dict(
        solver_layouts=int(prefix.size),
        first_success=dict(at42=counts(initial), at84=counts(by84 & ~initial),
                           at168=counts(all_seen & ~by84), absent=counts(~all_seen)),
        equal_budget=dict(initial_four=counts(prefix), by_continuation_count=mixtures,
                          continuation_only=counts(~prefix & deeper & ~wider),
                          fresh_only=counts(~prefix & wider & ~deeper),
                          both=counts(~prefix & wider & deeper),
                          neither=counts(~prefix & ~wider & ~deeper),
                          hindsight=counts(prefix | deeper | wider)))


def selection(valid, short, full):
    """Partition short and full individual reader mistakes and changes by cause."""
    def chosen(ids):
        return np.take_along_axis(valid, ids, 2)

    def counts(events):
        return dict(total=int(events.sum()), by_solver_reader=events.sum(1).tolist())

    have_early = valid[:, :, :8].any(2, keepdims=True)
    have_full = valid.any(2, keepdims=True)
    a, b = chosen(short), chosen(full)
    mixed_early = have_early & ~valid[:, :, :8].all(2, keepdims=True)
    mixed_full = have_full & ~valid.all(2, keepdims=True)
    return dict(decisions=int(a.size), short_errors=counts(~a), full_errors=counts(~b),
                mixed_early=counts(np.broadcast_to(mixed_early, a.shape)),
                mixed_full=counts(np.broadcast_to(mixed_full, b.shape)),
                missed_early=counts(~a & have_early), missed_full=counts(~b & have_full),
                new_solution_needed=counts(~a & b & ~have_early),
                early_alternative=counts(~a & b & have_early), lost=counts(a & ~b))


def reference(strict, exact, individual, linked):
    """Distinguish matching the reference from gaining a shortest route."""
    if strict.shape != exact.shape or (exact & ~strict).any() or linked.shape != individual.shape:
        raise ValueError("invalid reference comparison")
    both = (np.take_along_axis(strict, individual, 2) &
            np.take_along_axis(strict, linked, 2))
    x, y = [np.take_along_axis(exact, ids, 2) for ids in (individual, linked)]
    return {key: dict(linked_only=int((keep & y & ~x).sum()),
                      individual_only=int((keep & x & ~y).sum()))
            for key, keep in (("both_strict", both), ("one_strict", ~both))}


def analyze():
    saved = report.read(report.EVIDENCE / "report.json")
    # Repeat all job, hash, typing, ordering and array checks from the locked comparison.
    if report.report() != saved:
        raise ValueError("report did not reproduce")
    batches = []
    for seed in saved["solver_seeds"]:
        halves = []
        for part in ("first", "last"):
            job = saved["testing_jobs"][f"{seed}_{part}"]
            with np.load(report.JOBS / job / "groups.npz", allow_pickle=False) as pack:
                picks = pack["full"]
                full = [picks[:, report.READERS.index(key)::len(report.READERS)]
                        for key in ("private", "joint")]
                halves.append((pack["strict"], pack["short"], *full, pack["exact"]))
        batches.append([np.concatenate(pair) for pair in zip(*halves, strict=True)])
    valid, short, full, linked, exact = [np.stack(column) for column in zip(*batches, strict=True)]
    return dict(description="Exploratory. Availability is an upper bound. Policies cannot see outcomes.",
                solver_seeds=saved["solver_seeds"], reader_seeds=saved["reader_seeds"],
                coverage=coverage(valid), selection=selection(valid, short, full),
                reference=reference(valid, exact, full, linked))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(analyze(), indent=2, allow_nan=False) + "\n")
