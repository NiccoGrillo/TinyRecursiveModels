"""Retrospective fixed-width source mixtures from verified native2 decisions.

Use only source-local scores, energies and grid identities to choose an answer.
Read strict labels for the eligible slots after fixing that choice.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import report as r
from .diagnostic import verified

WINDOWS = {"early": ("early_score", 8), "archive": ("full_score", 24)}
# A gets the indicated number of lanes. Cycle the smaller partition in
# contiguous non-overlapping groups so every lane is replaced equally often.
SPLITS = (4, 6, 2)
SOURCES = {
    "C_split": ("continued", "continued", False),
    "R_split": ("released", "released", False),
    "C_R_same": ("continued", "released", False),
    "C_C_other": ("continued", "continued", True),
    "C_R_other": ("continued", "released", True),
    "R_R_other": ("released", "released", True),
}
PAIRS = (
    ("C_R_same", "C_split"), ("C_R_same", "C_joint"),
    ("C_R_other", "C_C_other"), ("C_R_other", "C_split"), ("C_R_other", "C_joint"),
    ("C_C_other", "C_split"), ("C_C_other", "C_joint"), ("C_R_other", "C_R_same"),
    ("C_split", "C_joint"), ("R_split", "R_joint"), ("R_R_other", "R_split"),
    ("C_R_same", "R_split"),
)


def patterns(k):
    """Boolean masks in original lane order. True assigns a trajectory to A."""
    r.require(k in SPLITS, "unknown partition")
    size = min(k, 8-k)
    blocks = np.arange(8)//size == np.arange(8//size)[:, None]
    return ~blocks if k > 4 else blocks


def rank_inputs(bank, window):
    """Exclude outcome flags, stored winners and scores from any later read."""
    key, width = WINDOWS[window]
    return bank[key], bank["first"][:, :width], bank["e"][:, :width]


def pick(a, b, lanes):
    """Map two local representative sets to the original clock-major slots.

    Grid IDs are only equality keys within one source's eligible slots. The
    original first occurrence can be outside that set. Never dereference it.
    """
    r.require(lanes.dtype == bool and lanes.shape == (8,) and lanes.any() and not lanes.all(),
              "invalid division of starts")
    n, fits, width = a[0].shape
    r.require(width in (8, 24) and fits == 4 and b[0].shape == (n, fits, width), "ranking window")
    left = np.tile(lanes, width//8)
    scores = np.full((n, fits, width), -np.inf, np.float32)
    for (values, first, energy), use in ((a, left), (b, ~left)):
        representatives = r.representatives(first[:, use], energy[:, use])
        scores[:, :, use] = np.where(representatives[:, None], values[:, :, use], -np.inf)
    r.require(np.isfinite(scores.max(2)).all(), "no eligible reader score")
    return scores.argmax(2)


def deploy(a, b, lanes, window):
    """Freeze the four reader decisions, then evaluate availability and return."""
    choice = pick(rank_inputs(a, window), rank_inputs(b, window), lanes)
    width = WINDOWS[window][1]
    left = np.tile(lanes, width//8)
    hits = np.empty((len(choice), width), bool)
    for bank, use in ((a, left), (b, ~left)):
        hits[:, use] = bank["strict"][:, np.flatnonzero(use)]
    return dict(available=hits.any(1, keepdims=True),
                selected=np.take_along_axis(hits, choice, 1))


def joint(bank, window):
    """Reference with one deduplication pass over the entire original panel."""
    scores, first, energy = rank_inputs(bank, window)
    choice = r.choice(scores.transpose(0, 2, 1), first, energy)
    r.require(np.array_equal(choice, bank["choice"][:, int(window == "archive")]),
              "original reader mismatch")
    hits = bank["strict"][:, :first.shape[1]]
    return dict(available=hits.any(1, keepdims=True),
                selected=np.take_along_axis(hits, choice, 1))


def policies(banks, window, k):
    """Axes are anchor stream, allocation, layout and individual reader."""
    lanes = patterns(k)
    output = {}
    for family, label in (("continued", "C_joint"), ("released", "R_joint")):
        rows = [joint(bank, window) for bank in banks[family]]
        output[label] = {key: np.repeat(np.stack([v[key] for v in rows])[:, None], len(lanes), axis=1)
                         for key in ("available", "selected")}
    for label, (a, b, other) in SOURCES.items():
        rows = [[deploy(banks[a][i], banks[b][1-i if other else i], use, window)
                 for use in lanes] for i in range(2)]
        output[label] = {key: np.stack([np.stack([v[key] for v in group]) for group in rows])
                         for key in ("available", "selected")}
    for name in ("C", "R"):
        r.require(np.array_equal(output[name+"_joint"]["available"], output[name+"_split"]["available"]),
                  "partition changed the original coverage")
    for result in output.values():
        r.require(not (result["selected"] & ~result["available"]).any(), "ineligible selection")
    return output


def rates(x):
    return dict(pct=float(100*x.mean()), positives=int(x.sum()), trials=int(x.size),
                by_anchor_pct=(100*x.mean((1, 2, 3))).tolist(),
                by_partition_pct=(100*x.mean((0, 2, 3))).tolist(),
                by_reader_pct=None if x.shape[-1] == 1 else (100*x.mean((0, 1, 2))).tolist())


def contrast(x, y):
    """All orientations, streams and readers stay paired in each 16-layout block."""
    r.require(x.shape == y.shape and x.ndim == 4 and x.shape[0] == 2, "unpaired policy outcomes")
    def blocks(v):
        # Mean over all policy replicas first, then over layouts in one block.
        return v.mean((0, 1, 3)).reshape(1, -1, r.BATCH).mean(2)
    est = r.paired(blocks(x), blocks(y), seed=27611)
    d = x.astype(int)-y
    by_layout = d.sum((0, 1, 3))
    return dict(change_pp=float(est["change_pp"]),
                low_pp=None if est["low_pp"] is None else float(est["low_pp"]),
                high_pp=None if est["high_pp"] is None else float(est["high_pp"]),
                by_anchor_pp=(100*d.mean((1, 2, 3))).tolist(),
                by_partition_pp=(100*d.mean((0, 2, 3))).tolist(),
                by_reader_pp=None if x.shape[-1] == 1 else (100*d.mean((0, 1, 2))).tolist(),
                trials=int(d.size), gains=int((d > 0).sum()), losses=int((d < 0).sum()),
                layouts_net_positive=int((by_layout > 0).sum()),
                layouts_net_negative=int((by_layout < 0).sum()))


def compare(x, y):
    available = contrast(x["available"], y["available"])
    selected = contrast(x["selected"], y["selected"])
    # The source of a switch can be loss of every valid candidate or a
    # ranking difference on a panel that had valid candidates both ways.
    gained = x["selected"] & ~y["selected"]
    lost = y["selected"] & ~x["selected"]
    return dict(available=available, selected=selected,
                selected_gains_from_new_coverage=int((gained & ~y["available"]).sum()),
                selected_losses_from_lost_coverage=int((lost & ~x["available"]).sum()),
                selected_gains_with_both_available=int((gained & y["available"]).sum()),
                selected_losses_with_both_available=int((lost & x["available"]).sum()))


def summarize(outcomes, k):
    return dict(a_lanes=[np.flatnonzero(use).tolist() for use in patterns(k)],
                rates={m: {key: rates(v) for key, v in row.items()} for m, row in outcomes.items()},
                differences={a+"-"+b: compare(outcomes[a], outcomes[b]) for a, b in PAIRS})


def analyze(root=r.EVIDENCE):
    panels, sources = verified(Path(root))
    banks = {family: [data for data, _ in panels[family]] for family in r.FAMILIES}
    windows = {key: {} for key in WINDOWS}
    halves = {}
    for key in WINDOWS:
        for k in SPLITS:
            rows = policies(banks, key, k)
            windows[key][f"{k}+{8-k}"] = summarize(rows, k)
            if k == 4:
                halves[key] = rows
    depth = compare(halves["early"]["C_R_same"], halves["archive"]["C_joint"])
    return dict(exploratory=True, sources=sources, posthoc_early_mixture_minus_continued_archive=depth,
                analysis_sha=r.sha(r.HERE/"mixtures.py"), layouts=r.N, batches=r.N//r.BATCH,
                seeds=list(r.SEEDS), readers=list(r.READER_SEEDS), windows=windows,
                notes=[
                    "Retrospective descriptive replay of the previously evaluated native2 Maze cohort. No new fits or acceptance rules.",
                    "Eight retained starts per comparison. Early uses step 42, archive reads steps 42, 84 and 168.",
                    "Strict availability is an oracle diagnostic. Selected uses one of four frozen private readers per decision.",
                    "C is continued and R released. At each anchor, A uses its stream. B uses the same stream or the other stream.",
                    "Joint uses the original full-panel deduplication. Split deduplicates independently inside each lane subset.",
                    "Rank the lowest-energy copy per grid in each subset by its saved private score. Ties use earliest clock then lane.",
                    "The 4+4 analysis swaps halves. The 6+2 and 2+6 sensitivities rotate the smaller block through four positions.",
                    "Average over anchors, orientations and separate readers before resampling 512 intact batches of 16 together.",
                    "Intervals are descriptive 95% percentiles over 20000 draws at seed 27611, conditional on weights and draws.",
                    "Trials count repeated deployments. The two orientations of C_C_other at 4+4 recur on swapping anchor streams.",
                    "After seeing the fixed-depth results, we compared the same-stream 4+4 early mix with the original continued archive.",
                    "Descent counts are equivalent lane work. Solver packing and runtime of a real two-weight implementation are unverified."
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, default=r.EVIDENCE)
    args = parser.parse_args()
    output = analyze(args.evidence)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False, sort_keys=True)+"\n")
    for key, rows in output["windows"].items():
        for name in ("C_R_same-C_split", "C_C_other-C_split", "C_R_other-C_C_other"):
            d = rows["4+4"]["differences"][name]
            print(key, name, d["available"]["change_pp"], d["selected"]["change_pp"])
