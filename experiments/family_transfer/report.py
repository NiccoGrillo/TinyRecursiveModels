"""Combine the two fixed FPRM transfer halves. No access to unsealed grids or labels."""
import argparse
from pathlib import Path

import numpy as np

from .controls import ARMS, BATCH, CLOCKS, CONTROLS, LANES, METHODS, SEEDS, require
from .transfer import (FRESH, HALF, N, TEST, check_fresh, check_preflight, checked,
                       config, digest, load, save)


def validate(data, n):
    expected = {"choice", "steps", "halted", "strict", "shortest", "exact", "first"}
    require(set(data) == expected and n % BATCH == 0, "unexpected arrays or batch count")
    q = data["choice"]
    require(q.shape == (n, len(CLOCKS), len(METHODS), len(SEEDS))
            and q.dtype == np.uint8 and q.max() < LANES and (q[:, :, 0] == 0).all()
            and (q[:, :, :-len(ARMS)] == q[:, :, :-len(ARMS), :1]).all(),
            "control decisions or fit order")
    first = data["first"]
    require(first.shape == (n, len(CLOCKS), LANES) and first.dtype == np.int16
            and (first >= 0).all() and (first <= np.arange(LANES)).all()
            and np.array_equal(np.take_along_axis(first, first, -1), first),
            "invalid duplicate map")
    learned = q[:, :, -len(ARMS):]
    reps = np.take_along_axis(first[:, :, None, :], learned, -1)
    require(np.array_equal(learned, reps), "reader did not use first duplicate")
    for name in ("strict", "shortest", "exact"):
        v = data[name]
        require(v.shape == first.shape and v.dtype == np.bool_
                and np.array_equal(np.take_along_axis(v, first, -1), v), "candidate flags")
    require((data["exact"] <= data["strict"]).all()
            and (data["strict"] <= data["shortest"]).all(), "grading inconsistency")
    t, h = data["steps"], data["halted"]
    require(t.shape == h.shape == (n, len(CLOCKS)) and t.dtype == np.int16
            and h.dtype == np.bool_ and (t > 0).all() and (t <= CLOCKS).all()
            and ((t == CLOCKS) | h).all(), "unexplained early halt")
    for arr in (t, h):
        z = arr.reshape(-1, BATCH, len(CLOCKS))
        require((z == z[:, :1]).all(), "unmatched native stop within batch")
    early = h[:, 0]
    require((t[~early, 1] > CLOCKS[0]).all(), "invalid late stopping time")
    for v in data.values():
        require(np.array_equal(v[early, 0], v[early, 1]), "early native halt was reset")


def read_half(root, pre, pre_sha, part):
    meta = load(root/"score.json")
    require(meta["half"] == part and meta["offset"] == part*HALF and meta["n"] == HALF
            and meta["table"] == TEST and meta["fresh"] == FRESH and meta["job"].isdecimal()
            and meta["preflight"] == pre_sha and meta["config"] == pre["config"]
            and meta["environment"] == pre["environment"], "unmatched half or preflight")
    for file, key in (("groups.npz", "groups_sha"), ("private.npz", "grids_sha"),
                      ("selections.npz", "selections_sha"), ("sealed.json", "seal_sha")):
        path = root/file
        if file == "groups.npz" or path.exists():
            checked(path, meta[key])
    if (root/"sealed.json").exists():
        keys = {"groups_sha", "total_s", "seal_sha"}
        require({k: v for k, v in meta.items() if k not in keys} == load(root/"sealed.json"),
                "score receipt changed after sealing")
    with np.load(root/"groups.npz", allow_pickle=False) as z:
        data = dict(z)
    validate(data, HALF)
    rows = meta["timing"]
    require(len(rows) == HALF//BATCH and meta["total_s"] >= meta["elapsed_s"] > 0,
            "timing data missing")
    for j, r in enumerate(rows):
        require(r["steps"] == data["steps"][j*BATCH].tolist()
                and r["halted"] == data["halted"][j*BATCH].tolist()
                and r["peak_bytes"] > 0 and r["including_copy_s"] >= r["seconds"] > 0
                and len(r["all_selectors_s"]) == (1 if r["halted"][0] else 2)
                and r["nonselection_s"] > 0 and min(r["all_selectors_s"]) > 0
                and np.isclose(r["seconds"], r["nonselection_s"]+sum(r["all_selectors_s"])),
                "batch or timing mismatch")
    return meta, data


def paired(primary, comparator):
    """Integer wins over fits and grouped percentile interval in percentage points."""
    require(primary.shape == comparator.shape and primary.ndim == 2
            and len(primary) % BATCH == 0 and primary.shape[1] == len(SEEDS)
            and primary.dtype == comparator.dtype == np.bool_, "expected paired outcomes")
    difference = primary.astype(np.int8)-comparator.astype(np.int8)
    means = difference.reshape(len(primary)//BATCH, -1).mean(1)
    effects, counts = np.unique(means, return_counts=True)
    lo = hi = None
    if len(effects) > 1:
        rng = np.random.default_rng(27611)
        m = rng.multinomial(len(means), counts/len(means), size=20000)
        boot = 100*(m*effects).sum(1)/len(means)
        lo, hi = np.quantile(boot, [.025, .975]).tolist()
    by_fit = 100*difference.mean(0)
    return dict(change_pp=float(100*means.mean()), low_pp=lo, high_pp=hi, by_fit_pp=by_fit.tolist(),
                gains=(difference > 0).sum(0).tolist(), losses=(difference < 0).sum(0).tolist(),
                criterion=bool(lo is not None and lo > 0 and by_fit.min() > 0))


def results(flags, choice):
    """Each deterministic rule has one decision per layout, each reader fit its own."""
    found = flags.any(1)
    mixed = found & ~flags.all(1)
    outcomes = np.take_along_axis(flags[:, None, :], choice, -1)
    primary = outcomes[:, METHODS.index("no_energy")]
    performance, comparison = {}, {}
    for j, name in enumerate(METHODS):
        v = outcomes[:, j]
        use = v if name in ARMS else v[:, :1]
        performance[name] = dict(pct=float(100*use.mean()), solved=use.sum(0).tolist(),
                                 overlooked=(found[:, None] & ~use).sum(0).tolist())
        if name != "no_energy":
            comparison[name] = paired(primary, v)
    return dict(available=int(found.sum()), absent=int((~found).sum()), mixed=int(mixed.sum()),
                all_correct=int(flags.all(1).sum()), by_view=flags.sum(0).tolist(),
                policies=performance, no_energy_minus=comparison)


def summarize(data):
    n = len(data["choice"])
    validate(data, n)
    by_clock = {}
    for d, clock in enumerate(CLOCKS):
        first = data["first"][:, d]
        steps = data["steps"][::BATCH, d]
        info = dict(halted_batches=int(data["halted"][::BATCH, d].sum()),
                    mean_updates_per_layout=float(LANES*steps.mean()),
                    min_steps=int(steps.min()), max_steps=int(steps.max()),
                    unique_grids_hist=np.bincount((first == np.arange(LANES)).sum(1),
                                                  minlength=LANES+1).tolist())
        for key in ("strict", "exact", "shortest"):
            info[key] = results(data[key][:, d], data["choice"][:, d])
        by_clock[str(clock)] = info
    primary = by_clock["400"]["strict"]["no_energy_minus"]
    return dict(layouts=n, batches=n//BATCH, reader_seeds=list(SEEDS),
                primary_pass=all(primary[k]["criterion"] for k in CONTROLS),
                failed_controls=[k for k in CONTROLS if not primary[k]["criterion"]],
                controls=list(CONTROLS), by_clock=by_clock)


def report(preflight, roots):
    check_fresh(Path(__file__).parent/"evidence"/"fresh.json")
    receipt = preflight/"preflight.json"
    pre_sha = digest(receipt)
    pre = load(receipt)
    ema = pre["config"]["ema"]
    require(set(ema) == {f"{s}_{k}_9600.pt" for k in ARMS for s in SEEDS}
            and len(set(ema.values())) == len(ema) and all(len(v) == 64 for v in ema.values()),
            "incomplete EMA receipt")
    check_preflight(pre, config(ema))
    halves = [read_half(p, pre, pre_sha, part) for part, p in enumerate(roots)]
    require(len(halves) == 2 and len({m["job"] for m, _ in halves}) == 2, "two distinct halves")
    data = {k: np.concatenate([d[k] for _, d in halves]) for k in halves[0][1]}
    require(len(data["choice"]) == N, "incomplete evaluation")
    out = summarize(data)
    blocks = [r for m, _ in halves for r in m["timing"]]
    out["timing"] = dict(
        generation_and_overhead_s=sum(r["nonselection_s"] for r in blocks),
        both_readings_all_selectors_s=sum(sum(r["all_selectors_s"]) for r in blocks),
        elapsed_s=[m["elapsed_s"] for m, _ in halves], total_s=[m["total_s"] for m, _ in halves],
        peak_bytes=max(r["peak_bytes"] for r in blocks))
    out["sources"] = dict(preflight_sha=pre_sha, preflight_job=pre["job"],
                          halves=[dict(job=m["job"], groups_sha=m["groups_sha"],
                                      receipt_sha=digest(root/"score.json"))
                                  for root, (m, _) in zip(roots, halves, strict=True)],
                          table_sha=TEST, fresh_sha=FRESH, config=pre["config"])
    out["notes"] = [
        "Primary comparison uses strict success at horizon 400 against every deterministic control.",
        "Controls counted once. Reader counts and gains or losses listed separately for each seed.",
        "Paired 95% percentile intervals over whole native batches, conditional on these fits and streams.",
        "Each horizon uses only its own eight grids. Early global halts are retained.",
        "Only the joint primary criterion is confirmatory. No training or speed comparison."
    ]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preflight", type=Path)
    parser.add_argument("halves", type=Path, nargs=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, report(args.preflight, args.halves))
