"""Reproduce the paired contrasts from compact outcome and decision archives.

Run on the directory containing four job subdirectories. Only evaluation.json,
decisions.npz and groups.npz are needed for each job. Keep grid arrays private.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
FIXED = tuple(f"fixed_{i}" for i in range(5))
METHODS = ("paired", "single", "none", "left", "right", "without", "displace", *FIXED)
TIMED = ("paired", "single", "none", *FIXED, "simultaneous")
SEEDS = (17, 53)
HALF, SAMPLES = 8192, 20000


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_arrays(path, n):
    """Rebuild the order of every distinct nomination before accepting wins."""
    with np.load(path / "groups.npz", allow_pickle=False) as pack:
        p = {k: pack[k] for k in pack.files}
    with np.load(path / "decisions.npz", allow_pickle=False) as d:
        require(set(d.files) == {"winner", "action", "rms", "edges", "keep", "scores", "energy"}
                and all(np.array_equal(d[k], p[k]) for k in d.files), "pre-grading decision drift")
    for k in ("scores", "energy", "keep", "strict", "shortest", "exact", "first"):
        require(p[k].shape == (n, len(METHODS), 8), "unaligned records")
    for k in ("strict", "shortest", "exact", "keep"):
        require(p[k].dtype == np.bool_, "nonbinary label")
    for k in ("energy", "scores", "rms"):
        require(np.isfinite(p[k]).all(), "nonfinite values")
    require(not (p["exact"] & ~p["strict"]).any() and not
            (p["strict"] & ~p["shortest"]).any(), "inconsistent labels")
    for k in ("strict", "shortest", "exact", "energy", "first"):
        require((p[k][:,:,:4] == p[k][:,:1,:4]).all(), "shared sources changed")
        for m in range(1, 4):
            expected = np.concatenate((p[k][:,-1,:4+m], p[k][:,-5,4+m:]), 1)
            if k != "first":
                require(np.array_equal(p[k][:,-5+m], expected), "ordinary policy drift")
    i = np.arange(8)
    first = p["first"]
    require(((0 <= first) & (first <= i)).all() and
            np.array_equal(np.take_along_axis(first, first, 2), first), "bad duplicate pointer")
    for k in ("strict", "shortest", "exact"):
        require(np.array_equal(np.take_along_axis(p[k], first, 2), p[k]), "duplicate label drift")
    e = p["energy"]
    equal = first[...,None] == first[...,None,:]
    better = (e[...,None] > e[...,None,:]) | ((e[...,None] == e[...,None,:]) & (i[:,None] > i))
    keep = ~(equal & better).any(-1)
    require(np.array_equal(keep, p["keep"]), "wrong duplicate representative")
    choice = np.where(keep, p["scores"], -np.inf).argmax(-1)
    require(np.array_equal(choice, p["winner"]), "winner drift")
    edges = p["edges"]
    require(edges.shape == (n,4,2) and (np.sort(edges[:,:,0], 1) == np.arange(4)).all()
            and np.array_equal(np.roll(edges[:,:,0], -1, 1), edges[:,:,1]), "non-cyclic donor pairs")
    for k in ("action", "rms"):
        require(p[k].shape == (n, len(METHODS), 4), "invalid action arrays")
    active = p["action"][:,:-5]
    require(((active >= 0) & (active < 4)).all() and (p["action"][:,-5:] == -1).all(),
            "unexpected action")
    require((p["rms"][:,-5:] == 0).all() and np.abs(p["rms"][:,:-5]-.60).max() < .003,
            "unequal displacements")
    return dict(strict=p["strict"], selected=np.take_along_axis(
        p["strict"], choice[...,None], 2).squeeze(2), available=p["strict"].any(2),
        exact=np.take_along_axis(p["exact"], choice[...,None], 2).squeeze(2),
        shortest=np.take_along_axis(p["shortest"], choice[...,None], 2).squeeze(2),
        layout=p["layout"])


def ratio(numerator, denominator, samples=SAMPLES):
    """Bootstrap whole layouts. Compress equal (numerator,denominator) pairs.

    The multinomial draws reproduce ordinary layout bootstrap sampling with
    replacement for each scalar contrast. Paired seeds are kept together.
    """
    a, b = np.asarray(numerator), np.asarray(denominator)
    require(a.shape == b.shape and a.ndim == 1 and (b >= 0).all(), "invalid layout totals")
    if not b.sum():
        return dict(points=None, low=None, high=None)
    values, counts = np.unique(np.stack((a,b),1), axis=0, return_counts=True)
    draws = np.random.default_rng(27611).multinomial(len(a), counts/len(a), size=samples)
    num, den = (draws @ values).T
    valid = den > 0
    empirical = 100*num[valid]/den[valid]
    low, high = (map(float, np.percentile(empirical, (2.5,97.5)))
                 if len(empirical) and np.ptp(empirical) > 0 else (None, None))
    return dict(points=float(100*a.sum()/b.sum()), low=low, high=high)


def contrast(a, b):
    d = a.astype(int)-b.astype(int)
    return dict(**ratio(d.sum(0), np.full(a.shape[1], len(a))),
                by_seed=(100*d.mean(1)).tolist(), gains=(d>0).sum(1).tolist(),
                losses=(d<0).sum(1).tolist())


def mechanism(strict):
    """Use all prespecified failed-source cohorts, not just winning recipients."""
    eligible = ~strict[:,:,0,:4].any(2)
    both, a, b, none, displaced = (strict[:,:,METHODS.index(name),4:].astype(int)
                                  for name in ("paired","left","right","without","displace"))
    weights = eligible.sum(0)*both.shape[-1]
    def summary(value):
        hits = value*eligible[...,None]
        return dict(**ratio(hits.sum((0,2)), weights),
                    by_seed_counts=hits.sum((1,2)).tolist())
    return dict(groups=eligible.sum(1).tolist(), recipients=weights.sum().item(),
                both_only=summary(both*(1-a)*(1-b)*(1-none)),
                lost_vs_any_ablation=summary((1-both)*np.maximum.reduce([a,b,none])),
                reverse_all=summary((1-both)*a*b*none),
                paired_minus_left=summary(both-a),
                paired_minus_right=summary(both-b),
                paired_minus_without=summary(both-none),
                interaction=summary(both-a-b+none),
                aligned_minus_displaced=summary(both-displaced))


def times_by_seed(timings):
    """Keep every measured timing explicitly attached to its generator seed."""
    require(set(timings) == set(SEEDS), "missing timing seed")
    values = {name: {} for name in TIMED}
    for seed in SEEDS:
        require(set(timings[seed]) == set(TIMED), "incomplete timing policies")
        for name in TIMED:
            row = timings[seed][name]
            t = np.asarray(row["seconds"])
            require(t.shape == (12,) and (t>0).all() and np.isfinite(t).all(), "timing")
            values[name][str(seed)] = float(1000*t.mean()/16)
    return values


def report(jobs):
    fresh = json.loads((HERE/"evidence"/"fresh.json").read_text())["test"]
    jobs = Path(jobs)
    records, hashes, timing = {}, {}, {}
    for f in sorted(jobs.glob("*/evaluation.json")):
        path, meta = f.parent, json.loads(f.read_text())
        key = meta["seed"], meta["part"]
        require(key[0] in SEEDS and key[1] in ("first","last") and key not in records,
                "unknown or duplicate shard")
        require(meta["source"] == fresh and meta["n"] == HALF and meta["batch"] == 16 and
                tuple(meta["methods"]) == METHODS, "wrong sample or policy order")
        require(digest(path/"groups.npz") == meta["groups_sha"] and
                digest(path/"decisions.npz") == meta["choice_sha"], "outcome digest mismatch")
        for name in ("pg.py", "pg_cache.py", "pg_model.py", "pg_rollout.py", "pg_eval.py", "LOCK.md"):
            require(digest(HERE/name) == meta["code"][name], "evaluation source drift")
        require(meta["fits"] == hashes.setdefault(key[0], meta["fits"]), "checkpoint changed")
        values = checked_arrays(path, HALF)
        i = 0 if key[1] == "first" else HALF
        require(meta["start"] == i and np.array_equal(values["layout"], np.arange(i, i+HALF)),
                "wrong layout IDs")
        records[key] = values
        if i == 0:
            timing[key[0]] = meta["timing"]
        else:
            require(meta["timing"] is None, "unexpected second-shard timing")
    require(len(records)==4, "incomplete evaluation")
    def stack(k):
        return np.stack([np.concatenate([records[s,p][k] for p in ("first","last")])
                         for s in SEEDS])
    results = {k:stack(k) for k in ("selected","available","exact","shortest")}
    rates, paired = {}, {}
    for i, name in enumerate(METHODS):
        rates[name] = {k:float(100*v[:,:,i].mean()) for k,v in results.items()}
        if i:
            paired[name] = {k:contrast(v[:,:,0], v[:,:,i]) for k,v in results.items()}
    # Additional descriptive counts for each row in the results notebook.
    failed = ~stack("strict")[:,:,0,:4].any(2)
    breakdown = {}
    for i, name in enumerate(METHODS):
        selected, available = (results[k][:,:,i] for k in ("selected","available"))
        breakdown[name] = dict(selected_by_seed=selected.sum(1).tolist(),
                               failed_by_seed=failed.sum(1).tolist(),
                               recovered_by_seed=(selected & failed).sum(1).tolist(),
                               available_on_failures=(available & failed).sum(1).tolist())
    primary = paired["single"]["selected"]
    passed = primary["low"] is not None and primary["low"] > 0 and min(primary["by_seed"]) > 0
    return dict(layouts=HALF*2, seeds=SEEDS, bootstrap=SAMPLES, rates_pct=rates,
                paired_minus=paired, primary_pass=passed, breakdown=breakdown,
                mechanism=mechanism(stack("strict")), milliseconds_per_layout=times_by_seed(timing))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    content = json.dumps(report(args.jobs), indent=2, allow_nan=False)+"\n"
    if args.out:
        args.out.write_text(content)
    else:
        print(content, end="")
