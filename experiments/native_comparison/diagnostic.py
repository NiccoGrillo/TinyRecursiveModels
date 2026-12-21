"""Retrospective checks of selector coverage on the frozen native2 replay.

Run python -m experiments.native_comparison.diagnostic --out PATH.
No solver, reader, fitting or evaluation table is needed.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import report as r

FIXED = ("energy", *r.CONTROLS)
REPORT_SHA = "9ba39ab5d41af16547a010793e3dd2272cef5a437e6f2d9d4351d3b3a7e254b7"


def verified(root):
    """Rebuild the frozen report, then load only the files bound by its verified receipts."""
    file = root/"report.json"
    r.require(r.sha(file) == REPORT_SHA, "unexpected native2 report")
    saved = r.read(file)
    r.require(saved["accounting"]["job"] == "9723358" and json.loads(json.dumps(r.report(root))) == saved,
              "native2 audit differs from the original report")
    bank = root/"jobs"/saved["accounting"]["job"]
    panels, sources = {}, {}
    for family in r.FAMILIES:
        panels[family], sources[family] = [], {}
        for seed in r.SEEDS:
            z = saved["deployments"][family][str(seed)]
            group = bank/z["key"]
            files = [group/"groups.npz", group/"confidence.npz"]
            r.require([r.sha(f) for f in files] == [z["groups_sha"], z["confidence_sha"]],
                      "changed panel or confidence selections")
            with np.load(files[0], allow_pickle=False) as g, np.load(files[1], allow_pickle=False) as c:
                panels[family].append((dict(g), dict(c)))
            sources[family][str(seed)] = {k: z[k] for k in ("key", "solver_sha", "groups_sha", "confidence_sha")}
    return panels, dict(job=saved["accounting"]["job"], report_sha=REPORT_SHA, test_sha=saved["test_sha"],
                        code=saved["manifest_sha"], files=sources)


def outcomes(records, metric):
    """One stream × layout × fit array per decision, with one column for a fixed choice."""
    by_stream = []
    for a, controls in records:
        flags = a[metric]
        hit, reached = r.selected(a, metric)
        row = dict(short=hit["short"], full=hit["full"], terminal=hit["terminal"],
                   early=reached["early"], end=reached["terminal"], available=reached["archive"],
                   slots=flags.sum(1, keepdims=True),
                   distinct=(flags & (a["first"] == np.arange(24))).sum(1, keepdims=True))
        selections = []
        for window in r.WINDOWS:
            indices = r.confidence_indices(a, controls, window)
            chosen = {k: np.take_along_axis(flags, indices[k], axis=1) for k in FIXED}
            selections.extend(chosen.values())
            if window == "archive":
                row.update(chosen)
                row["union"] = np.logical_or.reduce(list(chosen.values()))
        row["expanded"] = np.logical_or.reduce(selections)
        r.require(not (row["union"] & ~row["expanded"]).any()
                  and not (row["expanded"] & ~row["available"]).any(), "invalid union")
        by_stream.append(row)
    return {k: np.stack([s[k] for s in by_stream]) for k in by_stream[0]}


def union_summary(out, key):
    """Perfect hindsight among the selected outputs. No mixing between solver streams."""
    oracle, full = out[key], out["full"]
    missed = out["available"] & ~oracle
    losses = oracle & ~full
    recovered = missed & full
    win = r.contrast(full, oracle)
    r.require(win["gains"] == recovered.sum() and win["losses"] == losses.sum(), "union accounting")

    def distribution(x):
        return np.bincount(x[missed], minlength=25).tolist()

    return dict(coverage=r.summary(oracle), full_minus_union=win,
                overlooked_panels=int(missed.sum()), overlooked_layouts=int(missed.any(0).sum()),
                overlooked_by_valid_slots=distribution(out["slots"]),
                overlooked_by_distinct_valid_grids=distribution(out["distinct"]),
                overlooked_without_terminal_answer=int((missed & ~out["end"]).sum()),
                recovered_by_all_fits=int(recovered.all(2).sum()),
                recovered_by_no_fit=int((missed & ~full.any(2, keepdims=True)).sum()),
                lost_by_any_fit=int(losses.any(2).sum()), lost_by_all_fits=int(losses.all(2).sum()))


def early_vs_fixed(out, method, contrast):
    """Partition every short-reader and fixed-control failure by answer availability."""
    short, fixed = out["short"], out[method]
    early, available = out["early"], out["available"]
    r.require(not ((short & ~early) | (early & ~available) | (fixed & ~available)).any(),
              "inconsistent early or full eligibility")
    # Use the same four deployments even for the common fixed choice.
    def count(flags):
        return int(np.broadcast_to(flags, short.shape).sum())

    neither = count(~available)
    late_only = count(available & ~early)
    short_missed = count(early & ~short)
    late_chooser_missed = count(available & ~fixed)
    gains = count(short & ~fixed)
    losses_without_early = count(fixed & ~early)
    losses_with_early = count(fixed & early & ~short)
    r.require(gains == contrast["gains"] and losses_with_early+losses_without_early == contrast["losses"]
              and count(~short) == neither+late_only+short_missed
              and count(~fixed) == neither+late_chooser_missed, "failed early/late decomposition")
    return dict(control=method, decisions=int(short.size), short_failures=count(~short),
                fixed_failures=count(~fixed), no_archive_answer=neither,
                no_early_answer_but_late_available=late_only, short_missed_available=short_missed,
                fixed_missed_available=late_chooser_missed, short_wins=gains,
                short_losses_without_early_answer=losses_without_early,
                short_losses_with_early_answer=losses_with_early)


def family(out, best):
    short = {m: r.contrast(out["short"], out[m]) for m in FIXED}
    available, early, end = out["available"], out["early"], out["end"]
    return dict(rates={m: r.summary(out[m]) for m in ("short", "full", "terminal", *FIXED)},
                full_vs_archive_union=union_summary(out, "union"),
                sensitivity_all_windows=union_summary(out, "expanded"),
                short_minus_archive_control=short, short_vs_best=early_vs_fixed(out, best, short[best]),
                availability=dict(early=r.summary(early), archive=r.summary(available), terminal=r.summary(end),
                                  early_but_no_terminal=int((early & ~end).sum()),
                                  terminal_but_no_early=int((end & ~early).sum()),
                                  middle_only=int((available & ~early & ~end).sum()),
                                  empty_both_streams=int((~available).all(0).sum()),
                                  empty_one_stream=int(((~available).sum(0) == 1).sum())),
                full_missed_available=int((available & ~out["full"]).sum()),
                full_no_answer=int(np.broadcast_to(~available, out["full"].shape).sum()))


def summarize(panels):
    """Keep the same strict-best comparator for the other descriptive metrics."""
    best, results = {}, {}
    for metric in r.METRICS:
        streams = {f: outcomes(panels[f], metric) for f in r.FAMILIES}
        if metric == "strict":
            best = {f: max(FIXED, key=lambda m: out[m].sum()) for f, out in streams.items()}
        released, continued = streams["released"], streams["continued"]
        no_continued = ~continued["available"]
        neither = no_continued.all(0)
        released_any = released["available"].any(0)
        results[metric] = dict(
            **{f: family(out, best[f]) for f, out in streams.items()},
            common_descent_budget=dict(
                released_full_minus_released_terminal=r.contrast(released["full"], released["terminal"]),
                continued_full_minus_released_terminal=r.contrast(continued["full"], released["terminal"]),
                continued_full_minus_released_full=r.contrast(continued["full"], released["full"])),
            overlap=dict(continued_empty_panels=int(no_continued.sum()),
                         released_available_same_stream=int((no_continued & released["available"]).sum()),
                         continued_empty_both_streams=int(neither.sum()),
                         released_available_either_stream_when_both_continued_empty=int((neither & released_any).sum()),
                         all_four_archives_empty=int((neither & ~released_any).sum())))
    return results


def analyze(root=r.EVIDENCE):
    panels, sources = verified(Path(root))
    return dict(exploratory=True, sources=sources, layouts=r.N, batches=r.N//r.BATCH,
                seeds=list(r.SEEDS), readers=list(r.READER_SEEDS), fixed_controls=list(FIXED),
                metrics=summarize(panels), notes=[
                    "Retrospective, post hoc diagnostics on previously scored generated Maze layouts. No new decision gate.",
                    "Short ranks eight step-42 outputs. Full ranks all 24 outputs at steps 42, 84 and 168.",
                    "The archive union succeeds if energy or any of seven fixed selectors returns a correct answer from all 24.",
                    "The sensitivity union also includes the same rules restricted to each separate clock, up to 32 choices.",
                    "Both unions require labels. They bound only policies returning one of these choices on that same panel.",
                    "A panel is one solver stream on one layout. Each reader is a separate deployment. Counts of gains, losses and the short error decomposition use four decisions per panel.",
                    "Overlooked means at least one valid grid exists in the archive and the union misses it. Histograms use indices 0 to 24 and distinguish slots from unique grids.",
                    "The best archive control maximizes observed strict success within a family, with listed order breaking ties. It is reused for other metrics.",
                    "Intervals use 20000 paired resamples of 512 complete layout batches at seed 27611, conditional on the trained fits and stochastic draws.",
                    "All 95% intervals are descriptive. They account for neither multiple comparisons nor best-control selection.",
                    "The common budget is 1344 descents per layout. Terminal ranks only the last eight by energy. Reading, scoring and training costs differ.",
                    "Continued full versus released terminal changes solver weights, eligible outputs and selector. Continued versus released full changes solver weights at common draws.",
                    "Failure overlap across streams is an availability diagnostic. The released solver shares weights across streams. Continued solvers differ in weights and draws.",
                    "These are whole-grid correctness observations. They cannot identify a causal mechanism or an advantage at matched wall time."
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(analyze(), indent=2, allow_nan=False, sort_keys=True)+"\n")
