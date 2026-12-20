"""Reproduce the retrospective repair bounds without private grids or models.

python -m experiments.repair_opportunity.analyze
"""
import json
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

from . import opportunity as op


HERE = Path(__file__).resolve().parent
RECEIPT = HERE.parent/"family_transfer/evidence/jobs/9716956/opportunity"
SUMMARY_SHA = "1abdfaf246c597213a3bbaab93e69d2b8d416d632d13bc07896fd9deaeb3da2a"
LAYOUTS, SEEDS = 2*op.HALF, (17,53)
BOOT, RNG = 20000, 27611


def load():
    summary, archive = RECEIPT/"summary.json", RECEIPT/"opportunities.npz"
    op.check(op.digest(summary) == SUMMARY_SHA, "unexpected diagnostic receipt")
    meta = json.loads(summary.read_text())
    op.check(op.digest(archive) == meta["records_sha"] and op.digest(HERE/"opportunity.py") ==
             meta["script"] and meta["table"] == op.TABLE and meta["shards"] ==
             json.loads(json.dumps(op.SHARDS)) and meta["pairs"] == list(map(list,op.PAIRS))
             and meta["cycles"] == list(map(list,op.CYCLES)), "source or record mismatch")
    with np.load(archive,allow_pickle=False) as pack:
        d = dict(pack)
    # Check every original solver and row index against the old public flags.
    cursor = 0
    for job,(seed,offset,receipt) in op.SHARDS.items():
        root = HERE.parent/"history_control/evidence/jobs"/job
        op.check(op.digest(root/"score.json") == receipt, "changed archive receipt")
        src = json.loads((root/"score.json").read_text())
        op.check(op.digest(root/"groups.npz") == src["groups_sha"], "changed flags")
        with np.load(root/"groups.npz",allow_pickle=False) as pack:
            hit = pack["strict"][:,:8]
        rows = np.flatnonzero(~hit[:,:4].any(1))
        idx = slice(cursor,cursor+len(rows))
        op.check((d["seed"][idx] == seed).all() and
                 np.array_equal(d["layout"][idx], rows+offset) and
                 np.array_equal(d["single"][idx] == 0, hit[rows]) and
                 np.array_equal(d["fresh"][idx],hit[rows,4:].any(1)), "misaligned panels")
        cursor += len(rows)
    op.check(len(d["layout"]) == cursor == 1121, "wrong panel count")
    replay = op.summarize(d)
    for group, values in replay.items():
        for key, actual in values.items():
            saved = meta["results"][group][key]
            op.check(abs(actual-saved) < 1e-10 if isinstance(actual,float) else actual == saved,
                     f"historical diagnostic changed at {group}/{key}")
    return d


def total(x):
    return round(float(np.sum(x)), 8)


def count(x):
    return int(np.count_nonzero(x))


def by_seed(x,seed):
    return {str(k):total(x[seed == k]) for k in SEEDS}


def interval(layout, value):
    """Whole-layout bootstrap of model-pair availability contrasts, in points.

    Absent rows already had an answer in the protected prefix and contribute
    zero. Compress the empirical distribution before resampling layouts.
    """
    summed = np.bincount(layout,weights=value.astype(float),minlength=LAYOUTS)
    support,counts = np.unique(np.round(summed,12),return_counts=True)
    draw = np.random.default_rng(RNG).multinomial(LAYOUTS,counts/LAYOUTS,size=BOOT)
    scale = 100/(len(SEEDS)*LAYOUTS)
    boot = np.einsum("ij,j->i",draw,support)*scale
    return dict(points=round(float(summed.sum()*scale),6),
                interval=[round(float(v),6) for v in np.percentile(boot,(2.5,97.5))])


def allocation(fresh, possible, keep):
    """Average over independently uniform surviving lanes and ordered cycles.

    Each assigned pair succeeds exactly when it can supply a whole strict
    solution with arbitrary per-square mixing. The two averages factor only
    conditional on an archived row, under the two independent randomizations.
    """
    op.check(0 <= keep <= 4, "fresh count")
    f = np.stack([fresh[:,cols].any(1) for cols in combinations(range(4),keep)]).mean(0)
    edges = [[op.PAIRS.index(tuple(sorted((order[j],order[j+1 if j<3 else 0]))))
              for j in range(4-keep)] for order in permutations(range(4))]
    r = np.stack([possible[:,subset].any(1) for subset in edges]).mean(0)
    return f, r


def allocation_report(d):
    fresh = d["single"][:,4:] == 0
    complete = fresh.any(1)
    possible = d["pair"] == 0
    parts = {}
    for n in range(5):
        f,r = allocation(fresh,possible,n)
        p = f+(1-f)*r
        parts[str(n)] = dict(kept=total(f),lost=total(complete-f),supplied=total((1-f)*r),
                          ceiling=total(p),by_seed=by_seed(p,d["seed"]),
                          vs_fresh=interval(d["layout"],p-complete))
    # The cycle result does not cover adaptive pair assignment. Sensitivity
    # check with ties broken uniformly among the maximally separated pairs.
    gap = d["disagreements"]
    widest = gap == gap.max(1,keepdims=True)
    r = (widest & possible).sum(1)/widest.sum(1)
    f,_ = allocation(fresh,possible,3)
    p = f+(1-f)*r
    sensitivity = dict(kept=total(f),supplied=total((1-f)*r),ceiling=total(p),
                       by_seed=by_seed(p,d["seed"]),vs_fresh=interval(d["layout"],p-complete))
    return dict(uniform_cycle=parts, three_fresh_plus_widest=sensitivity)


def histogram(values):
    return {str(int(v)):int(n) for v,n in zip(*np.unique(values,return_counts=True),strict=True)}


def quartiles(x):
    return [float(v) for v in np.percentile(x,(0,25,50,75,100))]


def describe(d):
    ids,seed,fresh = d["layout"],d["seed"],d["fresh"]
    original = d["single"][:,:4].min(1)
    eight = d["single"].min(1)
    pair = d["pair"].min(1)
    four = d["all4"]
    possible = pair == 0
    unsupported = four > 0
    # If d_AB=0, minimizing borrowed symbols also minimizes the Hamming
    # distance to that oriented parent. Minimize over both directions and pairs.
    steps = np.where(d["pair"] == 0,d["borrowed"].min(1),901).min(1)
    strict_pair_only = possible & ~fresh
    low = d["single"][np.arange(len(ids)),d["low_energy"]]
    distinct = (d["disagreements"] > 0).all(1)
    agree = (d["disagreements"] == 0).all(1)
    op.check((four <= pair).all() and (pair <= original).all() and
             (steps[possible] >= original[possible]).all() and
             (four[agree] == original[agree]).all(), "support monotonicity")

    def info(mask):
        return dict(n=count(mask), layouts=len(np.unique(ids[mask])), by_seed=by_seed(mask,seed),
                    fresh=count(mask & fresh),missed=count(mask & ~fresh))

    def moves(mask):
        return {str(k):dict(first_four=count(mask & (original <= k)),
                            first_eight=count(mask & (eight <= k)), energy=count(mask & (low <= k)),
                            supplied_by_pair=count(mask & (steps <= k)))
                for k in (1,2,4,8)}

    distance = {}
    for lo,hi in ((1,1),(2,2),(3,4),(5,8),(9,16),(17,32),(33,900)):
        mask = (four >= lo) & (four <= hi)
        distance[str(lo)] = dict(**info(mask),same_as_single=count(mask & (original == four)),
                                 distinct=count(mask & distinct),identical=count(mask & agree))
    group = dict(**info(unsupported), bins=distance, full_histogram=histogram(four[unsupported]),
                 quartiles=quartiles(four[unsupported]),
                 missed_quartiles=quartiles(four[unsupported & ~fresh]),
                 first_four_single_quartiles=quartiles(original[unsupported]),
                 by_pair=count(unsupported & (pair < original)),
                 by_four=count(unsupported & (four < original)),
                 four_better_than_pair=histogram((pair-four)[unsupported]),
                 one_to_four_distinct=count(unsupported & (four <= 4) & distinct),
                 one_to_four_fresh_failed=count(unsupported & (four <= 4) & ~fresh),
                 one_to_four_help=count(unsupported & (four <= 4) & (original > four)),
                 near_only_by_sharing=count(unsupported & (four == 1) & ~fresh & (original > 1)),
                 far_no_help=count((four > 32) & (four == original)))
    target = strict_pair_only
    additions = dict(**info(target), edits=moves(target), copy_histogram=histogram(steps[target]),
                     any_vote=count(target & (d["votes"].min(1) == 0)),
                     canonical=count(target & (d["reference"].min(1) == 0)),
                     distinct=count(target & distinct),
                     one_pair=count(target & ((d["pair"] == 0).sum(1) == 1)),
                     cycle=total((d["pair"][target][:,np.array(op.CYCLES)] == 0).any(2).mean(1)),
                     available_ceiling=interval(ids,target))
    overlap = dict(both=count(possible & fresh),pair_only=count(target),
                   fresh_only=count(fresh & ~possible),neither=count(~fresh & ~possible),
                   four_only_over_pair=count((four == 0) & ~possible),
                   four_only_over_fresh=count((four == 0) & ~fresh),
                   all_four_vs_fresh=interval(ids,(four == 0).astype(int)-fresh))
    # These are examples chosen for explanation after seeing the results.
    examples = {}
    for layout in (8,268,8685):
        row, = np.flatnonzero((seed == 17) & (ids == layout))
        examples[str(layout)] = {k:v[row].tolist() for k,v in d.items()}
    return dict(receipt_sha=SUMMARY_SHA, seeds=SEEDS, boot=BOOT, rng=RNG,
                initial_misses=info(np.ones_like(fresh)), all_eight_miss=info(~fresh),
                distance=group, additions=additions, overlap=overlap,
                identical=dict(**info(agree),quartiles=quartiles(four[agree])),
                distinct=info(distinct), missed_moves=moves(~fresh),
                allocation=allocation_report(d), examples_seed17=examples)


if __name__ == "__main__":
    print(json.dumps(describe(load()),indent=2,allow_nan=False))
