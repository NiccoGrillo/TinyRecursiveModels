"""Exploratory C5 wrong-grid overlap after the registered score is verified.

Use the c5_diagnostic CLI. Only final predictions are compared. An exact
match cannot identify where a grid came from or why it was chosen.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import c5_score as score


ARMS = score.METHODS[:-1]


def overlap(protected, slots, valid):
    """Compare grids only on layouts missed by all seven earlier attempts."""
    n = len(protected)
    if (protected.ndim != 3 or protected.shape[1] != 7 or
            slots.shape != (n, len(ARMS), protected.shape[2]) or
            valid.shape != (n, len(ARMS)) or valid.dtype != bool):
        raise ValueError("unmatched uncovered panels")
    match = (slots[:, :, None] == protected[:, None]).all(-1)
    first, last = match[:, :, :4].any(-1), match[:, :, 4:].any(-1)
    if ((first | last) & valid).any():
        raise ValueError("valid slot matched a supposedly invalid earlier grid")
    hit = dict(zip(ARMS, valid.T, strict=True))

    def counts(arm, where):
        i = ARMS.index(arm)
        mask = where & ~hit[arm]
        a, b = first[:, i], last[:, i]
        wrong = int(mask.sum())
        same = int((mask & (a | b)).sum())
        return dict(n=int(where.sum()), valid=int((where & hit[arm]).sum()), wrong=wrong,
                    first_four_only=int((mask & a & ~b).sum()),
                    last_three_only=int((mask & ~a & b).sum()),
                    both=int((mask & a & b).sum()), neither=wrong-same,
                    any_match=same, pct_of_wrong=100*same/wrong if wrong else None)

    all_rows = np.ones(n, dtype=bool)
    lost = hit["release"] & ~hit["full"]
    paired = {}
    for arm in ("private", "retry", "release", "hide", "first4"):
        mask = ~hit["full"] & ~hit[arm]
        a = match[:, ARMS.index("full")].any(-1)
        b = match[:, ARMS.index(arm)].any(-1)
        paired[arm] = dict(full=counts("full", mask), other=counts(arm, mask),
                           full_only=int((mask & a & ~b).sum()),
                           other_only=int((mask & ~a & b).sum()))
    return dict(uncovered=n, methods={k: counts(k, all_rows) for k in ARMS},
                lost_release=counts("full", lost),
                restored={k: counts("full", lost & hit[k]) for k in ("first4", "hide", "private")},
                both_wrong=paired,
                interpretation="First four continued EBR attempts, last three adapted C3 attempts. "
                    "Within each row the four match categories partition wrong eighth grids. "
                    "Restored subsets can overlap. Paired comparisons restrict to two wrong eighth "
                    "attempts on the same layouts. Identical predictions may arise independently. "
                    "Hiding or replacing histories changes the input distribution. These are "
                    "exploratory counts for one fit, not a causal attribution.")


def report(cases, registered, training_root, folders):
    record = score.read(registered)
    score.require(record["verified"] and record["decision"] and
                  record["adjudication"]["c5_score.py"] == score.digest(Path(score.__file__)),
                  "first run the registered scoring")
    sources = {d.name: d for d in folders}
    score.require(len(sources) == len(folders) == len(record["jobs"]), "unexpected shard count")
    requests = [(sources[r["job"]], r["sealed_sha"]) for r in record["jobs"]]
    meta, x = score.cohort(cases, record["cohort"])
    jobs, headers, _, _ = score.verify_runs(requests, meta, record["cohort"], training_root)
    y = score.labels(cases, meta, x)
    raw = [score.replay(d, m, p, x, y) for (d, m, _), p in zip(jobs, headers, strict=True)]
    summary = score.summarize(*(np.concatenate(parts) for parts in zip(*raw, strict=True)))
    score.require(all(record[k] == v for k, v in summary.items()), "registered report changed")
    protected, slots, valid = [], [], []
    for (d, m, _), (team, outcomes, _) in zip(jobs, raw, strict=True):
        keep = ~team.any(1)
        path = d / "predictions.npz"
        with np.load(path, allow_pickle=False) as data:
            protected.append(data["protected"][keep])
            slots.append(data["slot"][keep])
        score.require(score.digest(path) == m["predictions"], "predictions changed during overlap")
        valid.append(outcomes[keep, :-1, 2])
    out = overlap(np.concatenate(protected), np.concatenate(slots), np.concatenate(valid))
    out["registered_sha"] = score.digest(registered)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cases", type=Path)
    cli.add_argument("registered", type=Path)
    cli.add_argument("training_root", type=Path)
    cli.add_argument("run", type=Path, nargs="+")
    a = cli.parse_args()
    print(json.dumps(report(a.cases, a.registered, a.training_root, a.run), indent=2, allow_nan=False))
