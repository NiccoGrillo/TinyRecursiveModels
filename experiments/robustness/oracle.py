"""Post-hoc Sudoku candidate substitutions using sealed grids, with no inference.

Run after copying all receipts and predictions for one cohort:
python -m experiments.robustness.oracle official WORK PUBLIC [--out REPORT.json]
python -m experiments.robustness.oracle fresh WORK PUBLIC [--out REPORT.json]

The default output is aggregate JSON on stdout. A positive gap means the
original deployed selector beat even perfect selection from the specified
alternative candidates. This is a bound for a specific substitution only.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import analyze
from . import sudoku as s
from .sudoku import require, sha

# Zero-based after the second view has been mapped back. The two parents are
# shared exactly across policies. Each rank is local to that view's selected site.
COLUMNS = dict(parent=[0,3], rank1=[1,4], rank2=[2,5],
               ordinary9=[8,21], ordinary10=[9,22], ordinary11=[10,23])
# Each component contributes two grids, one from each view. A perfect chooser
# scores 1 exactly when any whole board in that draw's specified set is correct.
BANKS = {
    "replace_rank2": ("parent", "rank1", "ordinary11"),
    "replace_rank1": ("parent", "rank2", "ordinary11"),
    "relaxed_replace_rank2": ("parent", "rank1", "ordinary10", "ordinary11"),
    "relaxed_replace_rank1": ("parent", "rank2", "ordinary10", "ordinary11"),
    "relaxed_replace_both": ("parent", "ordinary10", "ordinary11"),
    "hybrid_available": ("parent", "rank1", "rank2"),
    "rank1_only": ("rank1",),
    "rank2_only": ("rank2",),
    "parents_only": ("parent",),
    "parents_rank1": ("parent", "rank1"),
    "parents_rank2": ("parent", "rank2"),
}


def outcomes(hybrid, views, chosen, target):
    """One draw of both experiments, with paired original-board coordinates."""
    n = len(target)
    require(hybrid.shape == (n,6,81) and views.shape == (n,26,81)
            and chosen.shape == target.shape == (n,81), "unmatched Sudoku grids")
    require(np.array_equal(hybrid[:, COLUMNS["parent"]], views[:, COLUMNS["ordinary9"]]),
            "the two view parents must match exactly")
    require((hybrid == chosen[:, None]).all(-1).any(1).all(), "chosen grid outside hybrid")
    parts = {}
    for key, columns in COLUMNS.items():
        bank = views if key.startswith("ordinary") else hybrid
        parts[key] = (bank[:, columns] == target[:, None]).all(-1).any(1)
    result = {"hybrid": s.official.matches(chosen, target)}
    for key, components in BANKS.items():
        result[key] = np.logical_or.reduce([parts[c] for c in components])
    require((result["hybrid"] <= result["hybrid_available"]).all(), "impossible selection")
    return result


def verified_masks(sample, work, public):
    """Re-run the primary hash, replay, candidate, input, and prior-study checks."""
    meta = analyze.sudoku(sample, work, public)
    published = analyze.OUT/(sample+".json")
    if published.exists():
        require(json.loads(published.read_text()) == meta, "disagrees with published analysis")
    if sample == "official":
        require(not any(meta["changed_vs_public"].values()), "deterministic replay changed")
    path = work/"stress.npz" if sample == "fresh" else public/"test.csv"
    require(sha(path) == meta["test_sha256"], "changed evaluation sample")
    _, indices, strata = s.sample_inputs(path, sample)
    y = s.targets(path, sample, indices, meta["n"])
    rows = []
    for shard in meta["shards"]:
        folder = work/"sudoku/jobs"/shard["job"]
        pred = folder/"predictions.npz"
        require(sha(pred) == shard["locked"], "changed predictions")
        sl = slice(shard["start"],shard["stop"])
        with np.load(pred, allow_pickle=False) as rec:
            require(np.array_equal(rec["indices"], indices[sl]) and
                    np.array_equal(rec["strata"], strata[sl]), "prediction order mismatch")
            draws = [outcomes(rec[f"bank_hybrid{i}"], rec[f"bank_views{i}"],
                              rec[f"hybrid{i}"], y[sl]) for i in range(3)]
        rows.append({k:np.stack([draw[k] for draw in draws]) for k in draws[0]})
    masks = {k:np.concatenate([r[k] for r in rows], axis=1) for k in rows[0]}
    prior = {row["id"]:row for row in meta["rows"]}
    for i in range(3):
        row = prior[f"hybrid{i}"]
        require(row["count"] == masks["hybrid"][i].sum() and
                row["available"] == masks["hybrid_available"][i].sum(), "wrong hybrid totals")
    audit = {k:meta[k] for k in ("sample","n","jobs","test_sha256","order_sha256","code","plan")}
    audit["predictions_sha256"] = [p["locked"] for p in meta["shards"]]
    audit["analysis_sha256"] = sha(published) if published.exists() else None
    return masks, strata, audit


def summarize(masks, strata, fresh):
    """Preserve matching across views, all three transformations and whole batches."""
    achieved = masks["hybrid"]
    n = len(strata)
    require(n and n % s.BATCH == 0 and achieved.shape == (3,n), "partial batch or missing draw")
    require(all(v.shape == achieved.shape and v.dtype == np.bool_ for v in masks.values()),
            "unaligned outcomes")
    if fresh:
        require((np.ptp(strata.reshape(-1,s.BATCH),axis=1)==0).all(), "mixed fresh batch")
    # Public rank quartiles were shuffled before inference. Their subgroup
    # rates are descriptive. Grouping by rating before resampling would break batches.
    units = strata if fresh else np.zeros_like(strata)
    levels = np.unique(strata)
    rows = {}
    for name, mask in masks.items():
        by_draw = mask.sum(1)
        row = dict(rate_pct=float(100*mask.mean()), count_by_draw=by_draw.tolist(),
                   by_draw_pct=(100*by_draw/n).tolist(),
                   by_stratum_pct=[float(100*mask[:,strata==k].mean()) for k in levels])
        if name != "hybrid":
            effect = achieved.astype(np.int8)-mask.astype(np.int8)
            pair = analyze.estimate(effect, units, primary=False)
            pair["by_draw_pp"] = pair.pop("by_fit_pp")
            pair["by_stratum_pp"] = [float(100*effect[:,strata==k].mean()) for k in levels]
            pair["gains_by_draw"] = (effect>0).sum(axis=1).tolist()
            pair["losses_by_draw"] = (effect<0).sum(axis=1).tolist()
            parts = BANKS[name]
            row.update(components=list(parts), candidates=2*len(parts),
                       relaxed_search=name.startswith("relaxed_"), hybrid_minus_oracle=pair)
        rows[name] = row
    return rows


def report(sample, work, public):
    masks, strata, audit = verified_masks(sample, work, public)
    fresh = sample == "fresh"
    return dict(audit, diagnostic_sha256=sha(Path(__file__)), exploratory=True,
                draws=3, rows=summarize(masks, strata, fresh), zero_based_columns=COLUMNS,
                stratum_counts=np.unique(strata,return_counts=True)[1].tolist(),
                strata="24 clues, 23 clues" if fresh else "Public rating ranks from lowest to highest",
                bootstrap=dict(draws=analyze.DRAWS, seed=analyze.SEED, primary=False,
                               level=95, unit="intact 64-board batch", stratified=fresh),
                interpretation=(
                    "Post-hoc bounds on perfect selection among intact grids in one draw. "
                    "Each difference subtracts oracle availability from actual hybrid exact accuracy. "
                    "A gain means hybrid solved a board absent from the alternative set. "
                    "A loss means that set contained the answer when hybrid failed. "
                    "Count totals refer to board-draw pairs. Repeats stay together in the bootstrap. "
                    "Intervals are nominal and conditional on these weights, seeds and puzzles."),
                substitution=(
                    "Both round-9 parents match across policies. In each view keep one released child "
                    "and replace the other with the ordinary round-11 continuation of its parent. "
                    "These six-grid comparisons preserve 26 rounds of work and depth 11. "
                    "Relaxed searches can also read round 10. Keeping one child adds two readings "
                    "across views. Removing both children leaves only ordinary rounds 9, 10 and 11 "
                    "from both views, accessible in 22 rounds. Rank-only rows omit parents. "
                    "Labels are used only for offline bounds. No replacement policy was deployed."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=("official", "fresh"))
    parser.add_argument("work", type=Path)
    parser.add_argument("public", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = report(args.sample, args.work, args.public)
    if args.out:
        require(args.out.suffix == ".json" and not args.out.exists(), "use a fresh JSON path")
        s.save(args.out,data)
        print(args.out.name, sha(args.out))
    else:
        print(json.dumps(data,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
