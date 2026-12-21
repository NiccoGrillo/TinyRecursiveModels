"""Exploratory ceiling for choosing among already returned FPRM answers.

Run python -m experiments.family_transfer.selector_union --out PATH.
Only the existing, verified half-run flags are read. No selector is refitted.
"""
import argparse
from pathlib import Path

import numpy as np

from . import diagnostic, report, transfer
from .controls import BATCH, CLOCKS, CONTROLS, LANES, METHODS, SEEDS


def oracle(reader, covered, available, views):
    """Compare each deployment with perfect hindsight over a fixed set of outputs."""
    missed = available & ~covered
    recovered = reader & missed[:, None]
    lost = covered[:, None] & ~reader
    return dict(
        solved=int(covered.sum()), pct=float(100*covered.mean()),
        overlooked=int(missed.sum()),
        overlooked_by_successful_view_count=diagnostic.distribution(views[missed], LANES),
        recovered_by_every_fit=int(recovered.all(1).sum()),
        recovered_by_no_fit=int((missed & ~reader.any(1)).sum()),
        layouts_lost_by_any_fit=int(lost.any(1).sum()),
        layouts_lost_by_every_fit=int(lost.all(1).sum()),
        reader_minus_oracle=diagnostic.comparison(reader, np.broadcast_to(covered[:, None], reader.shape)))


def panel(flags, choice):
    """Each vote is one view. A repeated grid can occur in several views."""
    views = flags.sum(1)
    available = views > 0
    results = diagnostic.outcomes(flags, choice)
    reader = results[:, diagnostic.READER]
    # report.validate checks that deterministic choices agree across all fit positions.
    fixed = results[:, [METHODS.index(k) for k in CONTROLS], 0].any(1)
    extended = fixed | results[:, METHODS.index("identity"), 0]
    consensus = results[:, METHODS.index("consensus"), 0]

    def counts(mask):
        return dict(layouts=int(mask.sum()), consensus=int(consensus[mask].sum()),
                    selector_union=int(fixed[mask].sum()), union_plus_identity=int(extended[mask].sum()),
                    reader_by_fit=reader[mask].sum(0).tolist())

    return dict(
        available=int(available.sum()), unavailable=int((~available).sum()),
        reader_pct=float(100*reader.mean()), reader_solved_by_fit=reader.sum(0).tolist(),
        reader_overlooked_by_fit=(available[:, None] & ~reader).sum(0).tolist(),
        selector_union=oracle(reader, fixed, available, views),
        union_plus_identity=oracle(reader, extended, available, views),
        extra_layouts_from_identity=int((extended & ~fixed).sum()),
        by_successful_views={str(k): counts(views == k) for k in range(LANES+1)},
        successful_minority=counts((views > 0) & (2*views < LANES)))


def summarize(data):
    n = len(data["choice"])
    report.validate(data, n)
    return dict(
        exploratory=True, layouts=n, batches=n//BATCH, fit_order=list(SEEDS),
        selectors=list(CONTROLS), reader=METHODS[diagnostic.READER],
        by_clock={str(clock): {key: panel(data[key][:, t], data["choice"][:, t])
                               for key in ("strict", "exact")} for t, clock in enumerate(CLOCKS)},
        notes=[
            "Post hoc analysis of the previously scored sample. The original decision remains in report.json.",
            "The union succeeds when any fixed selector returns a correct grid. The extended union adds the original view.",
            "Each union requires labels and bounds only policies that choose among these outputs. Other scoring rules may do better.",
            "Successful views count all eight draws including repeats. A successful minority means one to three such views.",
            "Overlooked means some view succeeds but the named method fails. Harms are reader losses where the union succeeds.",
            "Counts refer to layouts. Reader gains and losses are separate for each fit. Reader percentages average all fits.",
            "Intervals use 20000 paired bootstrap draws of whole batches of 16 at seed 27611, preserving all fits together.",
            "Each 95% interval is descriptive and unadjusted for multiple comparisons, including both horizons and metrics.",
            "The fits and random streams are fixed. Subgroups were examined after seeing outcomes and have no decision gate."
        ])


def analyze():
    data, sources = diagnostic.verified()
    return dict(sources=sources, **summarize(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    transfer.save(parser.parse_args().out, analyze())
