"""Reproduce the main matched contrasts from anonymous counts, using only NumPy.

Pass --grades DIR to additionally compare against the nine private C9 archives.
The public table combines layouts that give identical contributions to all
contrasts. No maze, identity, per-slot grade or reader choice is released.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import c9_matched as replay

HERE = Path(__file__).parent / "evidence"
COLUMNS = ("layouts", "misses", "wins", "losses", "halves_disagree", "other_draw_hit",
           "one_same", "one_wins", "one_losses", "two_targets", "two_same", "two_wins", "two_losses")


def tabulate(flags):
    # Independent enumeration by target draw rather than rolling the screen mask.
    strict = flags[..., 1]
    groups = strict.any(-1)
    missed = ~groups[..., 0]
    native = strict[..., 0, :]
    different = native[..., :4].any(-1) ^ native[..., 4:].any(-1)
    observed = np.zeros((missed.shape[-1], len(COLUMNS)-1), np.int64)
    for s, t in np.ndindex(3, 3):
        targets = strict[s, t, :, :, 4:].any(-1)
        m = missed[s, t]
        partners = groups[s, t, :, 1:].sum(-1)
        screens = np.delete(missed[s], t, axis=0).sum(0)
        observed[:, 0] += m
        observed[:, 1] += m * partners
        observed[:, 2] += ~m * (2-partners)
        observed[:, 3] += different[s, t]
        observed[:, 4] += m & (screens < 2)
        same = targets[:, 0]
        hits = targets[:, 1:].sum(-1)
        observed[:, 8] += screens == 2
        for offset, weight in ((5, screens), (9, screens == 2)):
            observed[:, offset] += weight * same
            observed[:, offset+1] += weight * ~same * hits
            observed[:, offset+2] += weight * same * (2-hits)
    rows, counts = np.unique(observed, axis=0, return_counts=True)
    return np.column_stack((counts, rows))


def verify(table, reference):
    def check(ok):
        if not ok:
            raise ValueError("C9 layout totals do not reproduce the matched analysis")

    check(table.shape[1] == len(COLUMNS) and np.all(table >= 0)
          and np.all(table[:, 0] > 0) and sum(table[:, 0]) == 1000)
    x = dict(zip(COLUMNS[1:], np.repeat(table[:, 1:], table[:, 0], axis=0).T))

    def effect(delta, total, row, field):
        check(round(100 * float(delta.sum()) / total.sum(), 4) == row[field])
        for name, value in replay.interval(delta, total, replay.REPLICATES).items():
            check(value == row[name])

    check(x["misses"].sum() == reference["native_misses"])
    for key, prefix, targets in (("one_screen", "one", 2*x["misses"]),
                                 ("two_screens", "two", x["two_targets"]),
                                 ("all_eight_vs_mixed", "", np.full(1000, 9))):
        row = reference[key]
        same = x[prefix+"_same"] if prefix else targets - x["misses"]
        wins = x[prefix+"_wins"] if prefix else x["wins"]
        losses = x[prefix+"_losses"] if prefix else x["losses"]
        check(np.count_nonzero(targets) == row["mazes"] and 2*targets.sum() == row["comparisons"]
              and wins.sum() == row["gains"] and losses.sum() == row["losses"]
              and same.sum() == row["same"] and (2*same + wins - losses).sum() == row["partners"])
        effect(wins-losses, 2*targets, row, "net_pp")

    for key, bound in (("preserve_four", x["halves_disagree"]),
                       ("preserve_one", 2*x["other_draw_hit"] / (1-(7/8)**16))):
        pair = reference["panel"][key]
        effect(bound, np.full(1000, 18), pair["upper_envelope"], "estimate_pp")
        effect(x["wins"]-x["losses"]-bound, np.full(1000, 18), pair["mixed_minus_envelope"], "estimate_pp")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--grades", type=Path)
    args = cli.parse_args(argv)
    path = HERE / "c9_layout_counts.csv"
    if path.read_text().splitlines()[0] != ",".join(COLUMNS):
        raise ValueError("unexpected columns")
    table = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64)
    if args.grades and not np.array_equal(table, tabulate(replay.source.read_grades(args.grades))):
        raise ValueError("the public counts differ from the original C9 grades")
    verify(table, json.loads((HERE / "c9_matched.json").read_text()))
    print("C9 verified across 1,000 layouts. Both screens, full gain and both bounds reproduce.")


if __name__ == "__main__":
    main()
