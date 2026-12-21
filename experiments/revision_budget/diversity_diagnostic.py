"""Descriptive replication of the endpoint groups on the budget cohort.

Both registered reports and the earlier endpoint diagnostic are immutable.
Only sealed CPU records are used. No new performance test is defined.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..answer_revision import diversity_diagnostic as original
from . import report as locked

REPORT_SHA = "8c923962b7261fb752b6c5fa7dbf3ef032d9d53edf7b242c48f7a452f50b0b3e"
EARLIER_SHA = "60b1353c65710517a579565711a8a0fb9154ebb9a0f6474cd91412f16fed22f3"
EARLIER = locked.HERE.parent/"answer_revision/evidence"
COUNTS = original.counts


def earlier():
    """Reconstruct the original sealed endpoint counts with their unchanged code."""
    file = EARLIER/"diversity_diagnostic.json"
    locked.require(locked.sha(file) == EARLIER_SHA, "changed earlier diagnostic")
    data = original.report(EARLIER)
    locked.require(data == locked.read(file), "earlier replay differs")
    methods = {"paired_8000": "paired", "private_8000": "private", "width12": "width12"}

    def subset(row):
        return dict(panels=row["panels"], by_seed=row["by_seed"], distinct_layouts=row["distinct_layouts"],
                    methods={name: row["methods"][old] for name, old in methods.items()})

    return dict(diagnostic_sha=EARLIER_SHA, layouts=data["layouts"], seeds=data["seeds"],
                all_eight_failed=data["all_eight_failed"],
                by_distinct_first_four={k: subset(v) for k, v in data["by_distinct_first_four"].items()},
                all_eight_identical=subset(data["all_eight_identical"]))


def verified(root):
    """Repeat the registered cohort, fit, code and seal checks before using decisions."""
    file = root/"report.json"
    locked.require(locked.sha(file) == REPORT_SHA, "changed registered budget report")
    result = locked.report(root)
    locked.require(json.loads(json.dumps(result)) == locked.read(file), "registered budget replay differs")
    evaluation = root/"eval"
    reqs, _ = locked.ledger(evaluation)
    fits, source = locked.training(root), locked.cohort(root)
    receipts = [locked.receipt(evaluation, reqs[seed], fits, source, result["code"]) for seed in locked.SEEDS]
    locked.require([item for _, item in receipts] == result["jobs"], "changed evaluation receipt")
    records, sources = [], []
    for path, obj in receipts:
        records.append(locked.checked_arrays(path, obj["seed"]))
        keys = ("seed", "job", "evaluation_sha", "choice_sha", "groups_sha", "private_sha")
        sources.append(dict(seal_sha=locked.sha(path/"sealed.json"), **{k: obj[k] for k in keys}))
    return records, sources


def switches(keep, left, right):
    """Directions of change within a panel. Only returned strict outcomes enter."""
    gains, losses = keep & left & ~right, keep & right & ~left
    return dict(both=COUNTS(keep & left & right), gains=COUNTS(gains), losses=COUNTS(losses),
                net=int(gains.sum())-int(losses.sum()))


def analyze(records):
    locked.require(len(records) == len(locked.SEEDS), "incomplete anchor pair")
    for seed, record in zip(locked.SEEDS, records, strict=True):
        locked.validate(record, seed)
    keys = ("first", "strict", "choice", "edits")
    data = {k: np.stack([r[k] for r in records]) for k in keys}
    available = data["strict"].any(3)
    hit = np.take_along_axis(data["strict"], data["choice"][..., None], 3).squeeze(3)
    base = locked.INDEX["width8"]
    failed = ~available[:, :, base]
    identities = data["first"][:, :, base]
    distinct = original.distinct(identities, 4)
    unanimous = failed & (original.distinct(identities, 8) == 1)
    returned = {name: hit[:, :, j] for name, j in locked.INDEX.items()}

    def group(mask):
        methods = {}
        for name, j in locked.INDEX.items():
            kept = mask & returned[name]
            methods[name] = dict(available=COUNTS(mask & available[:, :, j]), returned=COUNTS(kept))
            if name in locked.DRAFTS:
                changes = (data["edits"][:, :, j] > 0).any(2)
                locked.require(not (kept & ~changes).any(), "recovery without a change")
                methods[name]["any_edit"] = COUNTS(mask & changes)
        budget = {a: switches(mask, returned[a+"_16000"], returned[a+"_8000"]) for a in locked.ARMS}
        peer = {str(b): switches(mask, returned[f"paired_{b}"], returned[f"private_{b}"]) for b in locked.STEPS}
        return dict(**COUNTS(mask), methods=methods, longer_minus_shorter=budget,
                    paired_minus_private=peer, net_longer_returns=sum(v["net"] for v in budget.values()))

    groups = {str(k): group(failed & (distinct == k)) for k in range(1, 5)}
    total = group(failed)
    locked.require(sum(g["panels"] for g in groups.values()) == total["panels"]
                   and sum(g["net_longer_returns"] for g in groups.values()) == total["net_longer_returns"],
                   "unreconciled endpoint groups")
    changes = np.stack([returned[m] for m in locked.DRAFTS])
    any_win = unanimous & changes.any(0)
    all_win = unanimous & changes.all(0)
    unanimous_row = group(unanimous)
    unanimous_row.update(any_editor=COUNTS(any_win), every_editor=COUNTS(all_win),
                         any_editor_but_not_width12=COUNTS(any_win & ~returned["width12"]))
    return dict(layouts=locked.N, seeds=list(locked.SEEDS), all_eight_failed=total,
                by_distinct_first_four=groups, all_eight_identical=unanimous_row)


def report(root=locked.EVIDENCE):
    records, sources = verified(Path(root))
    result = analyze(records)
    prior = earlier()
    locked.require(prior["seeds"] == result["seeds"], "seed ordering changed")
    return dict(exploratory=True, registered_report_sha=REPORT_SHA, sources=sources,
                analysis_sha=locked.sha(Path(__file__)), earlier_cohort=prior, **result,
                notes=[
                    "The earlier exploratory endpoint groups are reused on a separate generated sample. The budget protocol did not specify subgroup tests.",
                    "Each panel is one solver and one layout. Solver order is fixed. Distinct layouts can occur in more than one group across solvers.",
                    "All groups require no strict solution among eight originals. The number of distinct first-four grids defines the four disjoint groups.",
                    "Eight identical is nested in one distinct first-four grid. Any edit means any worker changed an endpoint, whether selected or correct.",
                    "Returned counts score one selected strict answer per method and panel. Gains and losses compare those answers within the same panel.",
                    "Net longer returns sum signed changes across paired and private arms, so they are not counts of unique layouts.",
                    "The earlier and later samples share weights. Their row numbers are unrelated. Neither agreement nor improvement identifies a mechanism."
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(locked.EVIDENCE.resolve()) and args.out.name != "diversity_diagnostic.json":
        parser.error("Use diversity_diagnostic.json to protect the registered evidence.")
    args.out.write_text(json.dumps(report(), indent=2, allow_nan=False, sort_keys=True)+"\n")
