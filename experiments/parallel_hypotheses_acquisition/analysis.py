"""Descriptive policy counts and protocol-specified paired parent bootstrap."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def summarize(rows):
    seeds = (17, 43, 107)
    policies = [row["policies"] for row in rows]
    rng = np.random.default_rng(8715)
    draws = rng.integers(len(rows), size=(5000, len(rows)))
    stats = {}
    for name in policies[0]:
        chosen = [p[name] for p in policies]
        info = [x["informative"] for x in chosen]
        both = [all(x["exact"]) for x in chosen]
        assert all(i or not b for i, b in zip(info, both))
        stats[name] = dict(informative=sum(info), both=sum(both),
            depart_from_pivot=sum(x["cell"] != p["initial_pivot"]["cell"] for x, p in zip(chosen, policies)))
    contrasts = {}
    def indicators(arm):
        names = [arm] if arm in policies[0] else [f"{arm}-{s}" for s in seeds]
        return np.array([[p[k]["informative"] for p in policies] for k in names], dtype=float)
    pairs = [("hypothesis", b) for b in ("serial", "ensemble", "initial_pivot", "no_disagreement")]
    if "reset-17" in stats:
        pairs += [("reset", b) for b in ("ensemble", "hypothesis")]
    for a, b in pairs:
        delta = indicators(a) - indicators(b)
        boot = delta.mean(axis=0)[draws].mean(axis=1)
        contrasts[f"{a} minus {b}"] = dict(gains=(delta > 0).sum(1).tolist(),
            losses=(delta < 0).sum(1).tolist(), mean=delta.mean(),
            interval95=np.quantile(boot, [.025, .975]).tolist(),
            interval975=np.quantile(boot, [.0125, .9875]).tolist())
    return dict(n=len(rows), random_expectation=float(np.mean([r["differences"]/r["blanks"] for r in rows])),
                policies=stats, contrasts=contrasts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    args = p.parse_args()
    with gzip.open(args.data, "rt") as src:
        print(json.dumps(summarize(json.load(src)["rows"]), indent=2))
