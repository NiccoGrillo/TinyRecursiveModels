"""Reconcile retrospective Sudoku-Extreme rating bands with the public scoreboard.

Run from the repository root with NumPy and SciPy installed.
python -m experiments.robustness.subgroups TEST_CSV SUDOKU_JOBS_DIR
Only aggregate counts and rates are exported. Do not supply subset masks.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import betaincinv

from experiments.official_eval import publish, sudoku
from experiments.official_eval.sudoku import require

DEST = Path(__file__).parent / "evidence" / "subgroups.json"
SCOREBOARD = publish.DEST / "sudoku.json"
PAIRS = (("uncertainty", "serial26"), ("hybrid", "views"), ("hybrid", "serial26"))
CUTS = (3, 17, 34)
MIN_SOURCE = 25000


def ratings(test):
    """Use only the supplied rating and source fields, in original CSV order."""
    require(sudoku.sha(test) == sudoku.TEST_HASH, "expected the pinned full public test file")
    values, sources = [], []
    with test.open(newline="") as stream:
        rows = csv.reader(stream)
        require(next(rows) == ["source", "question", "answer", "rating"], "CSV header")
        for source, _, _, rating in rows:
            values.append(int(rating))
            sources.append(source)
    require(len(values) == sudoku.N, "missing or extra test rows")
    return np.asarray(values), np.asarray(sources)


def verified_flags(jobs, reference):
    folders = [jobs / job for job in reference["jobs"]]
    require({d.name: publish.verify_files(d) for d in folders} == reference["receipts"],
            "receipt mismatch")
    parts = sorted((publish.verify_sudoku(d) for d in folders), key=lambda d: d["shard"])
    merged = sudoku.merge(parts)
    require(all(reference[k] == v for k, v in merged.items()), "official scoreboard mismatch")
    hits = {m: [] for m in reference["methods"]}
    for part in parts:
        with np.load(jobs / part["job"] / "flags.npz", allow_pickle=False) as archive:
            for m in hits:
                hits[m].append(archive[m])
    return {m: np.concatenate(pieces) for m, pieces in hits.items()}


def binomial_limits(k, n, tail):
    """Two-sided Clopper-Pearson. With zero trials the full range is possible."""
    return (0. if k == 0 else float(betaincinv(k, n-k+1, tail)),
            1. if k == n else float(betaincinv(k+1, n-k, 1-tail)))


def paired_limits(wins, losses, n, family):
    """Simultaneous bounds on q (2p - 1) for independent paired boards.

    q is the probability of discordance. Conditional on the number of
    discordances, the number of wins is binomial with success probability p.
    Bound both proportions and take the extrema across their joint rectangle.
    A union bound over proportions and contrasts needs no independence across
    overlapping groups. This also handles a subgroup with no discordances.
    """
    d = wins + losses
    require(0 <= wins <= d <= n and n > 0 and family >= 1, "invalid paired counts")
    tail = .05 / (4 * family)
    q = binomial_limits(d, n, tail)
    p = binomial_limits(wins, d, tail)
    corners = [100 * a * (2*b-1) for a in q for b in p]
    return min(corners), max(corners)


def bands(rating, source):
    """Fix the partitions using only metadata, without model outcomes."""
    cuts = np.quantile(rating, [.25, .50, .75], method="inverted_cdf")
    require(tuple(cuts) == CUTS, "unexpected public rating distribution")
    group = np.searchsorted(cuts, rating, side="left")
    full = [(None, i, group == i) for i in range(4)]
    # Only compare sources represented in quantity across all three upper bands.
    counts = [Counter(source[mask].tolist()) for _, _, mask in full[1:]]
    common = sorted(s for s in counts[0] if min(c[s] for c in counts) >= MIN_SOURCE)
    sensitivity = [(s, i, mask & (source == s)) for s in common for _, i, mask in full[1:]]
    return full, sensitivity


def summarize(rating, source, hits, selected, family):
    name, index, mask = selected
    lo = CUTS[index-1]+1 if index else int(rating.min())
    hi = CUTS[index] if index < len(CUTS) else int(rating.max())
    n = int(mask.sum())
    rows = []
    for m, flags in hits.items():
        count = int(flags[mask].sum())
        rows.append(dict(id=m, n=n, count=count, exact=100*count/n))
    pairs = []
    for a, b in PAIRS:
        wins = int((mask & hits[a] & ~hits[b]).sum())
        losses = int((mask & hits[b] & ~hits[a]).sum())
        low, high = paired_limits(wins, losses, n, family)
        pairs.append(dict(a=a, b=b, n=n, wins=wins, losses=losses,
                          delta=100*(wins-losses)/n, low=low, high=high))
    return dict(label=f"{lo}–{hi}", rating_min=lo, rating_max=hi, n=n, source=name,
                source_counts=dict(sorted(Counter(source[mask].tolist()).items())),
                rows=rows, comparisons=pairs)


def reconcile(groups, ref):
    require(sum(g["n"] for g in groups) == ref["n"], "wrong number of boards")
    for i, row in enumerate(ref["rows"]):
        require(all(g["rows"][i]["id"] == row["id"] for g in groups)
                and sum(g["rows"][i]["count"] for g in groups) == row["count"], "wrong exact count")
    pairs = {(p["a"], p["b"]): p for p in ref["comparisons"]}
    for i, key in enumerate(PAIRS):
        for outcome in ("wins", "losses"):
            require(sum(g["comparisons"][i][outcome] for g in groups) == pairs[key][outcome],
                    "wrong paired counts")


def analyze(test, jobs):
    rating, source = ratings(test)
    full, checks = bands(rating, source)
    family = (len(full) + len(checks)) * len(PAIRS)
    reference = publish.read(SCOREBOARD)
    hits = verified_flags(jobs, reference)
    groups = [summarize(rating, source, hits, item, family) for item in full]
    reconcile(groups, reference)
    return dict(dataset=reference["dataset"], split=reference["split"], n=reference["n"],
                test_sha256=sudoku.TEST_HASH, scoreboard_sha256=sudoku.sha(SCOREBOARD),
                model=reference["model"], checkpoint_sha256=reference["files"]["step_16275"],
                cuts=CUTS, family=family, level=95, exploratory=True,
                protocol="Whole-grid exact match in percent. Within each band, wins are boards solved "
                "by A only, losses by B only. The difference in percentage points is 100 × (wins − "
                "losses) / boards. Every contrast uses 26 TRM rounds per puzzle.",
                grouping="Empirical quartiles of the public rating field, ties assigned to the lower "
                "band. Keep zeros as recorded. The source mix differs strongly across bands. The "
                f"sensitivity table repeats the upper three bands within each source having ≥{MIN_SOURCE:,} "
                "boards in each. These rows overlap the main table.",
                uncertainty="Conservative simultaneous 95% limits over every reported pair and band. "
                "Bonferroni-adjusted Clopper–Pearson limits for discordance and the conditional win "
                "fraction, projected onto the paired difference. Treats boards as independent draws "
                "from a common distribution within each band, with fixed weights and procedure.",
                scope="Retrospective analysis of a previously examined benchmark. Intervals describe "
                "puzzle variation only. Rating is metadata and cannot establish a causal effect of "
                "difficulty. Source families may contain related puzzles. No new model runs.",
                groups=groups,
                sensitivity=[summarize(rating, source, hits, item, family) for item in checks])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path)
    parser.add_argument("jobs", type=Path)
    args = parser.parse_args()
    report = analyze(args.test, args.jobs)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False)+"\n")
    for g in report["groups"] + report["sensitivity"]:
        print(g["source"] or "All", g["label"], g["n"],
              [tuple(round(p[k], 3) for k in ("delta", "low", "high")) for p in g["comparisons"]])
