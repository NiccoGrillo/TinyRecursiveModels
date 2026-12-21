"""Exploratory endpoint diversity and peer ablations on completed revision runs.

Read-only CPU replay. The original decision rule and report remain unchanged.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import report as locked

REPORT_SHA = "52bdb96159ac023e5b98e556465298c90cc0cdaef36f4d7ed07bd47a66bcf8e4"
IDX = locked.INDEX


def verified(root):
    """Repeat the registered audit before using any candidate or decision flags."""
    original = root/"report.json"
    locked.require(locked.sha(original) == REPORT_SHA, "unexpected registered report")
    report = locked.report(root)
    locked.require(json.loads(json.dumps(report)) == locked.read(original), "registered replay differs")
    evaluation = root/"eval"
    requests, _ = locked.ledger(evaluation, scoring=True)
    records, sources = [], []
    for seed, job in zip(locked.SEEDS, report["jobs"], strict=True):
        jid = job["job"]
        # Revalidate the two sealed hashes, duplicate-aware choices, grades,
        # model identities and draw schedules on the exact arrays we will use.
        panels, _, receipt, _ = locked.evaluation_job(evaluation, requests[jid], report["training"])
        locked.require(job == receipt and job["seed"] == seed, "changed evaluation receipt")
        path = evaluation/"jobs"/jid
        if not path.exists():
            path = evaluation/"jobs"/str(seed)/jid
        sources.append(dict(**receipt, seal_sha=locked.sha(path/"sealed.json"),
                            evaluation_sha=locked.sha(path/"evaluation.json")))
        records.append(panels)
    return records, sources


def counts(mask):
    return dict(panels=int(mask.sum()), by_seed=mask.sum(1).tolist(),
                distinct_layouts=int(mask.any(0).sum()))


def distinct(first, width):
    """A first-occurrence pointer marks each different grid once in this prefix."""
    return (first[..., :width] == np.arange(width)).sum(2)


def one_example(mask, method, data, available, selected):
    """First qualifying solver and zero-based layout in registered order."""
    rows = np.argwhere(mask)
    if not len(rows):
        return None
    s, i = rows[0]
    j = IDX[method]
    slot = int(data["choice"][s, i, j])
    locked.require(slot >= 8 and selected[s, i, j], "example is not a returned draft")
    worker = slot-8
    order = data["order"][s, i]
    return dict(seed=locked.SEEDS[s], layout=int(i), method=method, selected_slot=slot,
                anchor=int(order[worker]), assigned_peer=int(order[(worker+1) % 4]),
                original_first=data["first"][s, i, j, :8].tolist(),
                draft_first=data["first"][s, i, j, 8:].tolist(),
                valid_drafts=data["strict"][s, i, j, 8:].tolist(),
                changed=data["edits"][s, i, j].tolist(),
                matches_peer=data["borrowed"][s, i, j].tolist(),
                outside_first_four=data["absent"][s, i, j].tolist(),
                methods_with_solution=[m for m in locked.METHODS if available[s, i, IDX[m]]],
                methods_returning_solution=[m for m in locked.METHODS if selected[s, i, IDX[m]]])


def analyze(records):
    locked.require(len(records) == len(locked.SEEDS), "missing solver")
    n = len(records[0]["layout"])
    for a in records:
        locked.validate(a, n)
    data = {k: np.stack([r[k] for r in records]) for k in records[0]}
    flags, choice = data["strict"], data["choice"]
    selected = np.take_along_axis(flags, choice[..., None], 3).squeeze(3)
    available = flags.any(3)
    failed = ~available[:, :, IDX["width8"]]
    first = data["first"][:, :, IDX["width8"]]
    diversity = distinct(first, 4)
    unanimous = distinct(first, 8) == 1

    def group(mask):
        methods = {}
        for j, name in enumerate(locked.METHODS):
            methods[name] = dict(available=counts(mask & available[:, :, j]),
                                 returned=counts(mask & selected[:, :, j]))
            if name in locked.DRAFTS:
                changed = (data["edits"][:, :, j] > 0).any(2)
                methods[name]["any_edit"] = counts(mask & changed)
        return dict(**counts(mask), methods=methods)

    groups = {str(k): group(failed & (diversity == k)) for k in range(1, 5)}
    locked.require(sum(g["panels"] for g in groups.values()) == failed.sum(), "diversity totals")
    returned = {m: failed & selected[:, :, IDX[m]] for m in locked.METHODS}
    paired, private, own, unlinked = (returned[m] for m in ("paired", "private", "own", "unlinked"))
    wins = paired & ~private
    remaining = wins & ~own
    exclusive = available.sum(2) == 1
    overlap = dict(paired=counts(paired), private=counts(private), both=counts(paired & private),
                   private_not_paired=counts(private & ~paired), paired_not_private=counts(wins),
                   paired_not_private_also_own=counts(wins & own),
                   paired_not_private_or_own=counts(remaining),
                   paired_not_private_or_own_also_unlinked=counts(remaining & unlinked),
                   paired_not_private_own_or_unlinked=counts(remaining & ~unlinked),
                   paired_only_available=counts(failed & available[:, :, IDX["paired"]] & exclusive),
                   private_only_available=counts(failed & available[:, :, IDX["private"]] & exclusive),
                   paired_only_available_and_returned=counts(paired & exclusive),
                   private_only_available_and_returned=counts(private & exclusive),
                   private_only_returned_with_identical_first_four=counts(private & exclusive & (diversity == 1)))
    examples = dict(
        paired=one_example(paired & exclusive, "paired", data, available, selected),
        private=one_example(private & exclusive & (diversity == 1), "private", data, available, selected))
    # Count attribution only for the chosen valid replacement, never an unused draft.
    agreement = {}
    for method in locked.ARMS:
        j = IDX[method]
        mask = returned[method]
        pick = choice[:, :, j].astype(int)-8
        locked.require((pick[mask] >= 0).all(), "failed panel selected an original")
        edits, matches, absent = (np.take_along_axis(data[k][:, :, j], pick.clip(0)[..., None], 2)[..., 0]
                                  for k in ("edits", "borrowed", "absent"))
        agreement[method] = dict(any_match=counts(mask & (matches > 0)),
                                 all_match=counts(mask & (matches == edits)),
                                 outside_first_four=counts(mask & (absent > 0)),
                                 multiple_edits=counts(mask & (edits > 1)))
    site = IDX["site_private"]
    lost = selected[:, :, IDX["width8"]] & ~selected[:, :, site]
    shortest = np.take_along_axis(data["shortest"][:, :, site], choice[:, :, site, None], 2)[..., 0]
    return dict(layouts=n, seeds=list(locked.SEEDS), all_eight_failed=counts(failed),
                by_distinct_first_four=groups, all_eight_identical=group(failed & unanimous),
                returned_overlap=overlap, selected_edits=agreement, examples=examples,
                private_site_control=dict(strict_losses=counts(lost),
                                          still_pass_shortest=counts(lost & shortest)))


def report(root=locked.EVIDENCE):
    records, sources = verified(Path(root))
    return dict(exploratory=True, original_report_sha=REPORT_SHA, sources=sources,
                analysis_sha=locked.sha(Path(__file__)), **analyze(records),
                notes=[
                    "Post hoc subgroup and overlap counts. No adjusted intervals, new gate or claim of mechanism.",
                    "A panel is a solver and layout. Seeds share layouts. Original failures require all eight strict flags false.",
                    "Diversity counts distinct whole grids among the four editable endpoints. It measures neither hidden states nor independence.",
                    "Overlap uses returned strict answers. Exclusive availability examines all registered methods on the shared eight starts, including only the retained one-site drafts.",
                    "The paired model's own replay replaces the peer with the anchor. Unlinked replaces the peer's earlier readings but keeps its endpoint.",
                    "Matching a designated peer does not imply copying. The private model never receives its peer.",
                    "Example indices are zero-based. Draft arrays use worker order. Repeated valid drafts can be the same complete grid.",
                    "The one-site displacement check uses the entire sample and the submitted shortest-path flag."
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(locked.EVIDENCE.resolve()) and args.out.name != "diversity_diagnostic.json":
        parser.error("Use diversity_diagnostic.json to protect the registered evidence.")
    args.out.write_text(json.dumps(report(), allow_nan=False, sort_keys=True, indent=2)+"\n")
