"""Completed generation studies for the atlas, from audited reports and job ledgers."""
import csv
from hashlib import sha256
from datetime import datetime
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean

from .current import comp, read, record


ROOT = Path(__file__).resolve().parents[3]
FIXED = tuple(f"fixed_{i}" for i in range(5))
REPLAYS = ("left", "right", "without", "displace")
WIDE = ("simultaneous", "parallel_private")


def _check(test, reason):
    if not test:
        raise ValueError(f"Inconsistent generation report for {reason}")


def _sources(root, folder, hints):
    """The build collects training and evaluation jobs by project name."""
    base = root / "experiments" / folder
    directory = base / "evidence/eval"
    with (directory / "allocation.psv").open(newline="") as src:
        finished = {r["JobIDRaw"]: datetime.fromisoformat(r["End"])
                    for r in csv.DictReader(src, delimiter="|")
                    if r["State"] == "COMPLETED" and r["ExitCode"] == "0:0"}
    jobs = [line.split() for line in (directory / "jobs.txt").read_text().splitlines() if line.strip()]
    shards = [(j[4], j[5]) for j in jobs if j[0] in finished and j[3] == "evaluate"]
    _check(len(finished) == len(shards) == 4 and
           set(shards) == {(s, p) for s in ("17", "53") for p in ("first", "last")}, folder)
    docs = {"Protocol": "LOCK.md", "Training report": "evidence/training.json",
            "Data audit": "evidence/fresh.json", "Training jobs": "evidence/allocation.psv",
            "Evaluation jobs": "evidence/eval/allocation.psv", "Evaluation requests": "evidence/eval/jobs.txt",
            "Evaluation": "recovery_eval.py" if hints else "pg_eval.py",
            "Analysis": "recovery_report.py" if hints else "pg_report.py"}
    return max(finished.values()).date().isoformat(), docs


def _names(hints):
    methods = {"paired": ("Two histories", "Train each worker with two distinct earlier attempts "
                          "assigned by a random cycle. Keep their probability records at steps 18, 30 and 42.")}
    if hints:
        methods["private"] = ("Private hints", "Train with the new worker’s own early readings in "
                              "both slots. Run two waves for the matched comparison.")
    methods["single"] = ("One history", "Train separately with one earlier attempt’s record repeated "
                         "in both slots. Keep the same network size.")
    if not hints:
        methods["none"] = ("No history", "Train separately with zero source records. The generator "
                           "still sees the puzzle, its own starting state and a random role.")
    for m, key in enumerate(FIXED):
        methods[key] = (f"{m} continued · {4-m} fresh",
                        f"Keep all four first answers. Continue {m} of those runs for 42 more steps "
                        f"and start {4-m} ordinary runs from scratch. Rank all eight answers.")
    if hints:
        methods.update(
            simultaneous=("Eight together", "Run eight ordinary attempts concurrently for 42 steps. "
                          "The parallel policies share their own noise draws."),
            parallel_private=("Private hints together", "Run eight attempts concurrently. Only the "
                              "last four may apply their own hints. Match the draws of Eight together."))
    methods.update(
        left=("Replay · first only", "Use the two-history model but repeat only the first source."),
        right=("Replay · second only", "Use the two-history model but repeat only the second source."),
        without=("Replay · own only", "Feed the two-history model the worker’s early readings twice.")
        if hints else ("Replay · no source", "Give the two-history model two empty source records."),
        displace=("Replay · shifted", "Keep both sources and the trained weights. Shift the second "
                  "source’s spatial positions by one third of the flattened grid."))
    return methods


def _count(rate, total):
    count = round(rate * total / 100)
    _check(0 <= count <= total and isclose(100 * count / total, rate, abs_tol=1e-8), "panel counts")
    return count


def _rows(b, methods, hints):
    n, seeds = b["layouts"], b["seeds"]
    raw = b["rates" if hints else "rates_pct"]
    _check(set(raw) == set(methods), "method list")
    total = n * len(seeds)
    rows = {}
    for key, (name, detail) in methods.items():
        d = raw[key]
        strict = d["strict_pct" if hints else "selected"]
        available = d["available_pct" if hints else "available"]
        shortest = d["shortest_pct" if hints else "shortest"]
        exact = d["exact_pct" if hints else "exact"]
        _check(0 <= exact <= strict <= shortest <= 100 and strict <= available <= 100, key)
        count = _count(strict, total)
        missed = _count(available, total) - count
        extra = {"Original path metric": f"{shortest:.3f}%", "Overlooked solutions": missed,
                 "Solver steps": 336, "Serial steps as run": 42 if key in WIDE else 84}
        r = dict(id=key, name=name, detail=detail, strict=strict, available=available, exact=exact,
                 count=count, total=total, extra=extra)
        if hints:
            _check(len(d["selected_by_seed"]) == len(seeds) and sum(d["selected_by_seed"]) == count
                   and d["overlooked"] == missed, key)
            r["seeds"] = [100 * value / n for value in d["selected_by_seed"]]
            failed = b["parallel_source_failures" if key in WIDE else "source_failures"]
            conditional = b["conditional"][key]
            extra.update({"Fit order": ", ".join(map(str, seeds)),
                          "First four failed": sum(failed),
                          "Recovered after those failures": conditional["selected"],
                          "Available after those failures": conditional["available"]})
            if key in b["actions"]:
                actions = b["actions"][key]
                extra["No hint, first hint, second hint"] = actions["counts"]
                extra["Mean cells changed per worker"] = f"{actions['average_support']:.2f}"
        elif "breakdown" in b:
            stats = b["breakdown"][key]
            _check(len(stats["selected_by_seed"]) == len(seeds)
                   and sum(stats["selected_by_seed"]) == count
                   and stats["failed_by_seed"] == b["mechanism"]["groups"],key)
            r["seeds"] = [100 * value / n for value in stats["selected_by_seed"]]
            extra.update({"Fit order": ", ".join(map(str, seeds)),
                          "First four failed": sum(stats["failed_by_seed"]),
                          "Recovered after those failures": sum(stats["recovered_by_seed"]),
                          "Available after those failures": sum(stats["available_on_failures"])})
        if key not in REPLAYS:
            if hints:
                timing = [b["timing"][str(s)]["methods"][key] for s in seeds]
                r["ms"] = fmean(t["ms_per_layout"] for t in timing)
                extra["Peak extra allocation"] = f"{max(t['peak_extra_bytes'] for t in timing)/1e9:.2f} GB"
            else:
                r["ms"] = _time(b, key)
            _check(isfinite(r["ms"]) and r["ms"] > 0, key)
        rows[key] = r
    return rows


def _time(b, key):
    return fmean(b["milliseconds_per_layout"][key][str(s)] for s in b["seeds"])


def _contrast(raw, a, b, text, rows):
    if "points" in raw:
        raw = dict(change_pp=raw["points"], low_pp=raw["low"], high_pp=raw["high"],
                   by_seed_pp=raw["by_seed"], gains=sum(raw["gains"]), losses=sum(raw["losses"]))
    availability = rows[a]["available"] - rows[b]["available"]
    text += f" Availability changed by {availability:+.3f} percentage points."
    c = comp(a, b, raw, text)
    _check(isclose(c["delta"], rows[a]["strict"] - rows[b]["strict"], abs_tol=1e-8) and
           len(c["seeds"]) == 2 and isclose(fmean(c["seeds"]), c["delta"], abs_tol=1e-8) and
           c["wins"] - c["losses"] == rows[a]["count"] - rows[b]["count"] and
           0 <= c["wins"] + c["losses"] <= rows[a]["total"], f"{a} versus {b}")
    return c


def _comparisons(b, rows, hints):
    target = "private" if hints else "single"
    metric = "strict" if hints else "selected"
    pairs = []
    for key in list(rows)[1:]:
        if key == target:
            detail = ("Primary · Two earlier histories versus the worker’s own early observations."
                      if hints else "Primary · Compare separately trained generators using two histories and one.")
        elif key in REPLAYS:
            detail = "Mechanism check · Keep the two-history weights and change the records at inference."
        elif key in FIXED:
            detail = "Descriptive · Same first wave and total work with a fixed split between depth and width."
        elif key in WIDE:
            detail = "Descriptive · Same layouts, separate parallel draws. Both methods use 336 solver steps."
        elif key == "single":
            detail = "Secondary · A second distinct history must improve on the separately fitted one-source model."
        else:
            detail = "Descriptive · Compare against a separately trained generator with no earlier records."
        pairs.append(_contrast(b["paired_minus"][key][metric], "paired", key, detail, rows))
    if hints:
        pairs.append(_contrast(b["parallel_private_minus_simultaneous"]["strict"],
                               "parallel_private", "simultaneous",
                               "Descriptive · Add private hints at matched simultaneous draws and depth.", rows))
    main = pairs[0]
    passed = main["low"] is not None and main["low"] > 0 and min(main["seeds"]) > 0
    _check(main["b"] == target and passed == b["primary_pass"], "primary decision")
    return pairs


def _mechanism(b, hints):
    m = b["mechanism"]
    counts = "total_by_seed" if hints else "by_seed_counts"
    wins = sum(m["both_only"][counts])
    losses = sum(m["lost_vs_any" if hints else "lost_vs_any_ablation"][counts])
    return (f"Among {m['recipients']:,} new attempts after all four originals failed, "
            f"{wins:,} succeeded with both histories and failed in all three replays that removed "
            f"one or both histories. Another {losses:,} failed with both but succeeded in at least "
            "one such replay. These are attempts before "
            "selection. Changing the perturbation alone can change an answer.")


def _study(root, hints):
    folder, sid = ("recovery_generator", "hints") if hints else ("paired_generation", "initial")
    report = read(root, folder)
    b = report["test"] if hints else report
    fresh = read(root, folder, "fresh")["test"]
    _check(b["layouts"] == fresh["rows"] == 16384 and b["seeds"] == [17, 53], "cohort")
    if hints:
        _check(not report["training"]["missing_fits"] and b["test_sha"] == fresh["sha256"]
               and b["deployments"] == 2 * b["layouts"] and b["mean_descents"] == 336,
               "completed hints")
    else:
        _check(b["bootstrap"] == 20000, "layout resampling")
    date, docs = _sources(root, folder, hints)
    rows = _rows(b, _names(hints), hints)
    pairs = _comparisons(b, rows, hints)
    followup = root / "experiments" / folder / "evidence/one_source.json"
    if hints and followup.exists():
        extra = read(root, folder, "one_source")
        _check(extra["source"] == sha256((followup.parent / "report.json").read_bytes()).hexdigest()
               and extra["layouts"] == b["layouts"] and extra["seeds"] == b["seeds"], "follow-up provenance")
        docs.update({"One-source analysis": "one_source.py", "Exploratory comparisons": "evidence/one_source.json"})
        for key, entry in extra["differences"].items():
            left, right = key.split("-")
            estimate = _contrast(entry["strict"], left, right,
                "Exploratory · Chosen after evaluating the primary comparison. Requires independent confirmation.", rows)
            _check(abs(rows[left]["available"]-rows[right]["available"]-entry["availability"]["change_pp"])<1e-8,
                   "follow-up coverage")
            estimate.update(exploratory=True, conditional=entry["first_wave_failed"])
            pairs.append(estimate)
        for key, counts in extra["action_counts_by_fit"].items():
            for seed, actions in zip(b["seeds"], counts):
                rows[key]["extra"][f"None, hint 1, hint 2 · fit {seed}"] = actions
    main = pairs[0]
    target = rows[main["b"]]
    result = "passed" if b["primary_pass"] else "did not pass"
    finding = (f"Two histories {result} the primary test against {target['name'].lower()} "
               f"({main['delta']:+.3f} percentage points, {main['wins']:,} gains and "
               f"{main['losses']:,} losses).")
    fixed = (*FIXED, "simultaneous") if hints else FIXED
    best = max(fixed, key=lambda k: rows[k]["strict"])
    baseline = "private" if hints else "none"
    margin = rows["paired"]["strict"] - rows[best]["strict"]
    availability = rows["paired"]["available"] - max(rows[k]["available"] for k in (*fixed, baseline))
    analysis = (f"The highest observed fixed-policy accuracy came from {rows[best]['name']} "
                f"({rows[best]['strict']:.3f}%). Two histories scored {margin:+.3f} points "
                f"against it. Availability differed by {availability:+.3f} points versus the "
                f"highest coverage among fixed policies and {rows[baseline]['name'].lower()}. ")
    if hints:
        title = "Temporary hints"
        question = "Do earlier attempts improve a temporary hint beyond the new worker’s own early evidence?"
        change = ("Keep four completed 42-step answers. Give four fresh attempts six ordinary steps. "
                  "A learned router reads each new attempt’s progress and the assigned histories. "
                  "It can leave the input unchanged or choose one of two hints affecting "
                  "up to 8% of positions. Apply it at steps 7–18, restore the input for 19–42, "
                  "then let the frozen reader choose among all eight complete answers.")
        training = ("Train each variant for 6,000 updates with extra weight on failed searches. "
                    "Run all three actions at matched noise and score all 81 combinations across four "
                    "workers. Train the router on expected utility and the hints on grid predictions. "
                    "Only the final averaged weights enter evaluation.")
        gates = b["gates"]
        _check(gates["primary"] == b["primary_pass"] and best == b["strongest_observed_fixed"], "hint gates")
        single = b["paired_minus"]["single"]["strict"]
        passed = "passed" if gates["single"] else "did not pass"
        analysis += (f"The separate two-versus-one test {passed} "
                     f"({single['change_pp']:+.3f} points). The simultaneous private model changed "
                     f"strict success by {next(p['delta'] for p in pairs if p['a']=='parallel_private'):+.3f} points versus eight ordinary parallel starts.")
        caveat = ("The two parallel policies share a separate set of draws. Their first-four failures "
                  "may differ from those of the sequential runs. ")
        terms = "hints paired private single"
    else:
        title = "Editing the starting state"
        question = "Do two earlier histories help a new attempt more than one earlier history?"
        change = ("Keep four completed 42-step answers. Before each of four fresh starts, a transformer "
                  "reads two earlier probability histories and selects one of four changes to its initial "
                  "state. Match the size of that change across learned policies. Run 42 ordinary steps "
                  "and let the frozen reader choose among all eight complete answers.")
        training = ("Train each variant for 8,000 updates with extra weight on failed searches. "
                    "An ordinary twin shares each worker’s noise. Reward choices that improve the "
                    "returned answer, availability or individual success. Also supervise intermediate "
                    "and final grids. Use only the final averaged weights.")
        analysis += (f"Against the trained no-history model, the difference was "
                     f"{b['paired_minus']['none']['selected']['points']:+.3f} points. "
                     f"Eight simultaneous starts were timed separately at {_time(b, 'simultaneous'):.2f} "
                     "ms per maze. Only the two-wave policies have accuracy measurements.")
        caveat = ""
        terms = "initial paired single none"
    fallback = "the worker’s own early readings" if hints else "zeros"
    training += (" During training, the paired model sees both histories 70% of the time, the first "
                 "or second alone 10% each, and neither 10%. The single-source model sees one history "
                 f"90% of the time. With no source the slots contain {fallback}. A one-history replay "
                 "therefore uses a condition the paired model experienced during training.")
    protocol = (f"{b['layouts']:,} fresh mazes, each run with solver fits 17 and 53. Match noise within "
                "the two-wave comparisons. Each policy spends 336 solver steps. Time complete deployments "
                "in batches of 16. Resample whole layouts with both fits together 20,000 times. Require a "
                "positive lower 95% bound and gains in both fits. Secondary intervals are descriptive.")
    study = record(folder, sid, title, question, change, training, protocol, finding, analysis,
                   caveat + _mechanism(b, hints), "Supported" if b["primary_pass"] else "Unsupported",
                   b["layouts"], ["paired", main["b"]], list(rows.values()), pairs,
                   terms + " communication reader ebr strict availability exact panel ms uncertainty", docs)
    study["date"] = date
    if not (root / "experiments" / folder / "OUTCOMES.md").is_file():
        del study["sources"]["Results"]
    return study


def initial(root: Path = ROOT):
    """The separately fitted single-source generator is the primary control."""
    return _study(root, hints=False)


def hints(root: Path = ROOT):
    """The separately fitted private hint model is the primary control."""
    return _study(root, hints=True)
