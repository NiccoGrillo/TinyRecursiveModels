"""Descriptive recovery counts after all eight split starts fail strict scoring.

This is a CPU replay of completed decisions. Cross-half equality is only
observable in the separately packed joint control.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import report as locked

REPORT_SHA = "7a905c7c61a8679fe3c17e3ebae6905a1eae44ae6d94a14a65057962661330f7"
INDEX = {m: j for j, m in enumerate(locked.METHODS)}


def verified(root):
    """Repeat the registered model, code, seal, duplicate and winner checks."""
    file = root/"report.json"
    locked.require(locked.sha(file) == REPORT_SHA, "unexpected registered report")
    result = locked.report(root)
    locked.require(json.loads(json.dumps(result)) == locked.read(file), "registered replay differs")
    top = root/"jobs"/result["accounting"]["job"]
    panels, sources = {}, {}
    for seed in locked.SEEDS:
        path = top/str(seed)
        info = result["deployments"][str(seed)]
        # Recheck both file hashes on the exact scored panels used below.
        panels[seed] = locked.arrays(path, info)
        sources[str(seed)] = {k: info[k] for k in ("decisions_sha", "grids_sha", "selections_sha", "score_sha")}
    return panels, result, dict(job=top.name, report_sha=REPORT_SHA, seals_sha=result["seals_sha"],
                                table_sha=result["table_sha"], deployments=sources)


def counts(mask):
    return dict(panels=int(mask.sum()), by_anchor=mask.sum(1).tolist(),
                distinct_layouts=int(mask.any(0).sum()))


def rate(num, den):
    return 100*int(num)/int(den) if den else None


def switches(eligible, x, y):
    """For either panels or reader deployments, both sides have identical eligibility."""
    use = np.broadcast_to(eligible, x.shape)
    wins = use & x & ~y
    losses = use & y & ~x
    axes = tuple(range(1, x.ndim))
    joint = int((use & x & y).sum())
    neither = int((use & ~x & ~y).sum())
    locked.require(wins.sum()+losses.sum()+joint+neither == use.sum(), "switch accounting")
    return dict(trials=int(use.sum()), mixed_only=int(wins.sum()), two_only=int(losses.sum()),
                both=joint, neither=neither, net=int(wins.sum())-int(losses.sum()),
                net_by_anchor=(wins.sum(axes)-losses.sum(axes)).tolist())


def analyze(panels, n=locked.N):
    locked.require(set(panels) == set(locked.SEEDS), "incomplete anchor pair")
    for a in panels.values():
        locked.validate(a, n)
    first, strict, choices = (np.stack([panels[s][k] for s in locked.SEEDS])
                              for k in ("first", "strict", "choices"))
    available = strict.any(-1)
    returned = np.take_along_axis(strict, choices, axis=3)
    mixed, two, split, joint = (INDEX[k] for k in ("mixed", "two", "split", "joint"))
    failed = ~available[:, :, split]
    # The split scorer assigns independent identity labels to the two groups.
    # Count distinct grids inside each half only, never across that boundary.
    left = (first[:, :, split, :4] == np.arange(4)).sum(2)
    right = (first[:, :, split, 4:] == np.arange(4, 8)).sum(2)
    constant_halves = failed & (left == 1) & (right == 1)
    joint_failed = ~available[:, :, joint]
    joint_identical = joint_failed & (first[:, :, joint] == 0).all(2)
    locked.require(not (failed[..., None] & strict[:, :, mixed, :4]).any()
                   and not (failed[..., None] & strict[:, :, two, :4]).any(), "anchor solved failed panel")

    def selection(mask):
        return switches(mask[..., None], returned[:, :, mixed], returned[:, :, two])

    def group(mask):
        size = int(mask.sum())
        decisions = size*len(locked.READERS)
        rows = {}
        for name in ("mixed", "two"):
            j = INDEX[name]
            reached = mask & available[:, :, j]
            hits = mask[..., None] & returned[:, :, j]
            rows[name] = dict(available=counts(reached), available_pct=rate(reached.sum(), size),
                              returned=int(hits.sum()), returned_pct=rate(hits.sum(), decisions),
                              returned_by_anchor=hits.sum((1, 2)).tolist(),
                              returned_by_reader=hits.sum((0, 1)).tolist(),
                              all_readers=counts(hits.all(2)), any_reader=counts(hits.any(2)),
                              missed_available=int(reached.sum()*len(locked.READERS)-hits.sum()))
        return dict(**counts(mask), decisions=decisions, methods=rows,
                    availability_switches=switches(mask, available[:, :, mixed], available[:, :, two]),
                    returned_switches=selection(mask))

    groups = {str(k): group(failed & (left == k)) for k in range(1, 5)}
    whole = group(failed)
    locked.require(sum(g["panels"] for g in groups.values()) == whole["panels"], "endpoint groups")
    for field in ("availability_switches", "returned_switches"):
        for key in ("mixed_only", "two_only", "both", "neither"):
            locked.require(sum(g[field][key] for g in groups.values()) == whole[field][key],
                           "endpoint switch totals")
    return dict(layouts=n, anchors=list(locked.SEEDS), readers=list(locked.READERS),
                split_failed=whole, by_distinct_first_four=groups,
                split_failed_each_half_constant=group(constant_halves),
                joint_failed_all_eight_identical=group(joint_identical),
                packing=dict(failure_status_differs=counts(failed ^ joint_failed),
                             joint_identical_and_split_constant_halves=counts(joint_identical & constant_halves),
                             joint_identical_outside_split_failure=counts(joint_identical & ~failed),
                             split_constant_halves_outside_joint_identical=counts(constant_halves & ~joint_identical)),
                outside_split_failure=selection(~failed))


def report(root=locked.EVIDENCE):
    panels, frozen, sources = verified(Path(root))
    result = analyze(panels, locked.N)
    inside = result["split_failed"]["returned_switches"]
    outside = result["outside_split_failure"]
    for field, attr in (("mixed_only", "gains"), ("two_only", "losses"), ("trials", "trials")):
        locked.require(inside[field]+outside[field] == frozen["primary"][attr], "primary switch count differs")
    return dict(**result, exploratory=True, sources=sources, analysis_sha=locked.sha(Path(__file__)),
                notes=[
                    "Post hoc subgroup counts conditional on eight wrong split starts. No new test or selection rule.",
                    "Availability counts solver-layout panels. Each panel contributes four dependent reader decisions.",
                    "The first four starts are identical across split, mixed and two. Every recovery on split failures comes from the replacement half.",
                    "Left endpoint counts are unique whole grids within the first four starts. Equal endpoints can have different hidden states.",
                    "Each half constant is a within-half condition only. The split identity map cannot establish equality across halves.",
                    "All eight identical uses the joint control and joint failure only. Separate packing can change candidates, even when panel identifiers coincide.",
                    "The residual switch counts outside the split failures reconcile the full-sample primary gains and losses.",
                    "These are conditional associations at fixed fits. Subgroups can contain the same layout under different anchors."
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(locked.EVIDENCE.resolve()) and args.out.name != "rescue.json":
        parser.error("Use rescue.json to protect the registered evidence.")
    args.out.write_text(json.dumps(report(), indent=2, allow_nan=False, sort_keys=True)+"\n")
