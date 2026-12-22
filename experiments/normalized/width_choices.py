"""Exploratory W1 audit of the frozen Boolean outcomes. No model or raw grids.

Run at the normalized root on Isambard using Python 3.6+ and NumPy.
Each pair of donors shares the original one-solver decision. Keep all
solver, donor and noise choices together when resampling a maze.
"""
import hashlib
import json
from pathlib import Path

import numpy as np


DIGEST = "d4435907983246c8fe86e8e18706fa58c889c6f65e6f5525fda36681ad802911"
SCHEDULES = ("w8d42", "w16d21", "w16d42", "w32d21", "w32d42")
N = 1000


def require(ok):
    if not ok:
        raise ValueError("W1 decision audit mismatch")


def decompose(before, after):
    """Split changes in exact returns by availability on the same maze."""
    require(before.shape == after.shape and before.dtype == after.dtype == np.bool_)
    a, b = before[..., -1, 0], after[..., -1, 0]
    x, y = before[..., 0, 0], after[..., 0, 0]
    require(not ((x & ~a) | (y & ~b)).any())
    both = a & b
    new, lost = ~a & b, a & ~b
    gained, displaced = both & ~x & y, both & x & ~y
    values = dict(new=new, new_return=new & y, lost=lost, lost_return=lost & x,
                  both=both, gained=gained, displaced=displaced,
                  displaced_to_valid=displaced & after[..., 0, 1],
                  gained_from_valid=gained & before[..., 0, 1])
    counts = {k: int(v.sum()) for k, v in values.items()}
    counts.update(n=int(a.size), net=int(y.sum())-int(x.sum()))
    require(counts["net"] == counts["new_return"] - counts["lost_return"]
            + counts["gained"] - counts["displaced"])
    return counts


def interaction(d):
    """Exploratory difference in donor effect, in percentage points."""
    require(d.shape == (6, 3, N) and d.dtype == np.int8 and np.abs(d).max() <= 2)
    sums = d.sum((0, 1))
    values, counts = np.unique(sums, return_counts=True)
    ci = None
    if len(values) > 1:
        draws = np.random.default_rng(2145307).multinomial(N, counts / N, size=50000)
        ci = np.quantile((draws @ values) * (100 / d.size), [.025, .975]).round(6).tolist()
    return dict(pp=round(100 * int(sums.sum()) / d.size, 6), ci95=ci,
                by_anchor=(d.reshape(3, -1).mean(1)*100).round(6).tolist())


def reader_errors(f):
    """Distinguish choosing a different shortest route from failing strict validity."""
    require(f.dtype == np.bool_ and f.shape[-2:] == (4, 3))
    exact, strict = f[..., 0, 0], f[..., 0, 1]
    ref, valid = f[..., -1, 0], f[..., -1, 1]
    require(not ((exact & ~strict) | (ref & ~valid) | (exact & ~ref) | (strict & ~valid)).any())
    return dict(other_strict_when_reference=int((ref & strict & ~exact).sum()),
                failed_strict_when_reference=int((ref & ~strict).sum()),
                failed_strict_when_only_alternative=int((valid & ~ref & ~strict).sum()))


def audit(root):
    raw = (root / "aggregate.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DIGEST)
    report = json.loads(raw)
    path = root / "outcomes.npz"
    require(hashlib.sha256(path.read_bytes()).hexdigest() == report["outcomes"])
    out = dict(aggregate=DIGEST, outcomes=report["outcomes"], exploratory=True,
               resampling="50000 whole layouts, seed 2145307", donors={}, contrasts={})
    require(report["selectors"] == ["local", "vote", "energy", "available"]
            and report["metrics"] == ["exact", "strict", "shortest"])
    out["reader_errors"] = {}
    with np.load(path, allow_pickle=False) as data:
        for name in SCHEDULES + tuple("mix_"+k for k in SCHEDULES):
            errors = reader_errors(data[name])
            misses = report["rates"][name]["reader_misses"]
            require(errors["other_strict_when_reference"] + errors["failed_strict_when_reference"] == misses[0]
                    and errors["failed_strict_when_reference"] + errors["failed_strict_when_only_alternative"] == misses[1])
            out["reader_errors"][name] = errors
        out["single_16x21_vs_8x42"] = decompose(data["w8d42"], data["w16d21"])
        changes = {}
        for key in SCHEDULES:
            a = data[key].repeat(2, axis=0)
            b = data["mix_"+key]
            require(a.shape == b.shape == (6, 3, N, 4, 3))
            counts = decompose(a, b)
            ref = report["contrasts"]["mix_"+key+"_vs_"+key]
            require(counts["new"] == ref["available_exact"]["gains"]
                    and counts["lost"] == ref["available_exact"]["losses"]
                    and counts["new_return"] + counts["gained"] == ref["local_exact"]["gains"]
                    and counts["lost_return"] + counts["displaced"] == ref["local_exact"]["losses"])
            out["donors"][key] = counts
            changes[key] = b.astype(np.int8) - a
        for high, low in (("w8d42", "w16d21"), ("w16d42", "w16d21"), ("w32d42", "w32d21")):
            d = changes[high] - changes[low]
            out["contrasts"][high+"_minus_"+low] = dict(
                returned=interaction(d[..., 0, 0]), available=interaction(d[..., -1, 0]),
                strict=interaction(d[..., 0, 1]))
    return out


if __name__ == "__main__":
    print(json.dumps(audit(Path("width/jobs/9848425")), indent=2, allow_nan=False))
