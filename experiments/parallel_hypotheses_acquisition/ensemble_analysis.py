"""Paired parent-level comparisons for the fresh disagreement attribution test."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def summarize(rows):
    assert len({r["id"] for r in rows}) == len(rows)
    p = [r["policies"] for r in rows]
    counts = {k: dict(informative=sum(row[k]["informative"] for row in p),
                      both=sum(all(row[k]["exact"]) for row in p)) for k in p[0]}
    rng = np.random.default_rng(8715)
    ix = rng.integers(len(rows), size=(5000, len(rows)))
    def scores(key):
        keys = [key] if key in counts else [f"{key}-{s}" for s in (17, 43, 107)]
        return np.array([[row[k]["informative"] for row in p] for k in keys], dtype=float)
    comparisons = {}
    for a, b in (("tv", "entropy"), ("ensemble", "confidence"), ("ensemble", "misaligned"), ("ensemble", "tv")):
        d = scores(a) - scores(b)
        boot = d.mean(0)[ix].mean(1)
        comparisons[f"{a} minus {b}"] = dict(gains=(d > 0).sum(1).tolist(), losses=(d < 0).sum(1).tolist(),
            difference=d.mean(), interval95=np.quantile(boot, [.025, .975]).tolist())
    return dict(n=len(rows), counts=counts, comparisons=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    with gzip.open(args.results, "rt") as src:
        print(json.dumps({k: summarize(v) for k, v in json.load(src).items()}, indent=2))
