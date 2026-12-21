"""Completed, live Maze allocation study. Read the audited aggregates only."""
import csv
from datetime import datetime
from math import isclose
from pathlib import Path
from statistics import mean

from .current import comp, read, record


PROJECT = "allocation_frontier"
ROOT = Path(__file__).resolve().parents[3]
FAMILY = ("risk", "wide16", "wide18")
METHODS = {
    "gain": ("Expected gain", 651, "Continue the five mazes with the highest estimated chance of a rescue minus the chance of spoiling a correct answer."),
    "full": ("Full depth", 1344, "Continue all eight starts to step 168 on every maze. Rank the 24 grids saved at steps 42, 84 and 168 together."),
    "risk": ("Error risk", 651, "Continue the five mazes with the highest predicted chance of a wrong early answer. This uses the same solver work as expected gain."),
    "wide16": ("16 short starts", 672, "Add eight starts to the original eight. Run all 16 together to step 42 and choose among their final grids."),
    "wide18": ("18 short starts", 756, "Add ten starts to the original eight. Run all 18 together to step 42 and choose among their final grids."),
    "short": ("8 short starts", 336, "Stop all eight starts at step 42. A single trained reader chooses one of their grids."),
}


def _receipts(folder, report):
    with (folder / "evidence/allocation.psv").open(newline="") as src:
        ledger = {r["JobIDRaw"]: r for r in csv.DictReader(src, delimiter="|")}
    jobs, ends = [], []
    for seed in report["solvers"]:
        fit = report["jobs"][str(seed)]
        job = fit["job"]
        row = ledger[job]
        if (row["JobName"] != f"ph-front-{seed}" or row["State"] != "COMPLETED"
                or row["ExitCode"] != "0:0" or int(row["ElapsedRaw"]) != fit["seconds"]):
            raise ValueError(f"Unmatched completed frontier job {job}")
        jobs.append(job)
        ends.append(datetime.fromisoformat(row["End"]))
    return jobs, max(ends).date().isoformat()


def _rows(b):
    metrics = b["metrics"]
    strict = metrics["strict"]
    for key, (name, work, detail) in METHODS.items():
        score = strict["accuracy"][key]
        count = sum(map(sum, score["by_fit"]))
        possible = sum(map(sum, strict["available"][key]["by_fit"]))
        if (b["descents"][key] != work or possible - count != strict["overlooked"][key]
                or not isclose(count * 100 / b["decisions"], score["pct"])
                or not isclose(possible * 100 / b["decisions"], strict["available"][key]["pct"])):
            raise ValueError(f"Inconsistent frontier totals for {key}")
        timings = [t["standalone"][key] for t in b["timing"]]
        extra = {
            "Solver updates per maze": work,
            "Valid grid overlooked": f"{possible - count:,}",
            "Solver order": "17, 53",
            "Strict by reader · 17, 53, 79, 107": " · ".join(f"{p:.3f}%" for p in score["reader_pct"]),
            "Time by solver": " · ".join(f"{t['ms_per_layout']:.2f} ms" for t in timings),
            "Peak allocated": f"{max(t['peak_bytes'] for t in timings)/1e9:.2f} GB",
            "Peak above resident models": f"{max(t['peak_extra_bytes'] for t in timings)/1e9:.2f} GB",
            "Historical path metric": f"{metrics['shortest']['accuracy'][key]['pct']:.3f}%",
        }
        if key in ("gain", "risk"):
            for seed, timing in zip(b["solvers"], b["timing"]):
                t = timing["speedup_vs"][key]["full"]
                extra[f"Speed vs full · solver {seed} · 95%"] = (
                    f"{t['speedup']:.3f}× [{t['low']:.3f}, {t['high']:.3f}]")
            diag = [d[key] for d in b["diagnostics"]]
            extra.update({
                "Early mistakes corrected": f"{sum(d['actual_rescues'] for d in diag):,}",
                "Early successes lost": f"{sum(d['actual_regressions'] for d in diag):,}",
                "Answers changed by compaction vs replay": f"{sum(sum(d['compact_changed_answers']) for d in diag):,}",
                "Returned step · 42, 84, 168": " · ".join(
                    f"{sum(d['returned_clock_counts'][i] for d in diag):,}" for i in range(3)),
            })
        yield dict(id=key, name=name, detail=detail, strict=score["pct"],
                   exact=metrics["exact"]["accuracy"][key]["pct"],
                   available=strict["available"][key]["pct"], count=count, total=b["decisions"],
                   seeds=score["solver_pct"], ms=mean(t["ms_per_layout"] for t in timings), extra=extra)


def _interval(c, prefix=""):
    low, high = (c[prefix + field + "_pp"] for field in ("low", "high"))
    return "unavailable" if low is None else f"[{low:+.4f}, {high:+.4f}] pp"


def _comparisons(b):
    contrasts = b["metrics"]["strict"]["contrasts"]
    primary = contrasts["gain-full"]
    expected = dict(work=b["work_ratio"] <= .5, speed=min(b["speedup"]) >= 1.5,
                    accuracy=primary["low_pp"] is not None and primary["low_pp"] > -.10)
    if (primary != b["primary"] or b["gates"] != expected or b["efficiency_pass"] != all(expected.values())
            or b["work_ratio"] != b["descents"]["gain"]/b["descents"]["full"]
            or b["speedup"] != [t["speedup_vs"]["gain"]["full"]["speedup"] for t in b["timing"]]):
        raise ValueError("Inconsistent frontier primary decision")
    first = ["gain-full", *("gain-"+m for m in FAMILY)]
    for pair in first + sorted(set(contrasts) - set(first)):
        a, rival = pair.split("-")
        if rival.startswith("replay_"):
            continue  # These counterfactuals have no standalone execution.
        c = contrasts[pair]
        if c["gains"] - c["losses"] != round(c["change_pp"] * b["decisions"] / 100):
            raise ValueError(f"Inconsistent frontier switches for {pair}")
        if pair == "gain-full":
            detail = ("Primary efficiency test. Require a lower 95% limit above −0.10 pp, at most "
                      "half the solver updates and at least 1.5× throughput on each solver.")
        elif a == "gain" and rival in FAMILY:
            gate = b["secondary"][rival]
            bound = c["adjusted_low_pp"] is not None and c["adjusted_low_pp"] > 0
            signs = min(c["reader_pp"] + c["solver_pp"]) > 0
            passed = b["efficiency_pass"] and bound and signs
            if gate != dict(positive_adjusted_lower=bound, positive_signs=signs, superiority=passed):
                raise ValueError(f"Inconsistent frontier secondary decision for {pair}")
            decision = ("Descriptive only because the primary test failed." if not b["efficiency_pass"] else
                        "Superiority established." if passed else "Superiority unresolved.")
            detail = (f"Secondary. {decision} The table shows adjusted limits. "
                      f"Nominal 95% interval {_interval(c)}. Bonferroni 98⅓% interval {_interval(c, 'adjusted_')}. "
                      "Require a positive adjusted lower limit and positive means for each solver and each reader. "
                      "Reader means in seed order 17, 53, 79, 107 are "
                      + ", ".join(f"{x:+.4f}" for x in c["reader_pp"]) + " pp.")
        else:
            detail = "Descriptive comparison of the returned grids under the two live policies."
        row = comp(a, rival, dict(c, by_seed_pp=c["solver_pp"]), detail)
        if a == "gain" and rival in FAMILY:
            row.update(nominal_low=row["low"], nominal_high=row["high"], nominal_level=95,
                       low=c["adjusted_low_pp"], high=c["adjusted_high_pp"], level=100-5/3)
        yield row


def _replay(root, b):
    """The one-slot test is a separate offline contrast, never a live method."""
    data = read(root, PROJECT, "slots")
    acc = b["metrics"]["strict"]["accuracy"]
    if (data["study"] != "frontier" or data["layouts"] != b["layouts"]
            or data["paired_batches"] != b["batches"] or data["base_pct"] != acc["short"]["pct"]
            or data["full_pct"] != acc["full"]["pct"]):
        raise ValueError("Unmatched frontier replay")
    c = data["slots"]["1"]["gain_minus_risk"]
    passed = c["low_pp"] is not None and c["low_pp"] > 0 and min(c["solver_pp"]) > 0
    decision = "passed" if passed else "did not pass"
    return (f" Separately, a one-slot replay using stored full-size endings {decision} its accuracy test. "
            f"Gain minus risk was {c['change_pp']:+.4f} pp with 95% interval {_interval(c)}. "
            "The replay gives no live timing.")


def frontier(root: Path = ROOT):
    """Return one completed study. Keep the pending card until its report exists."""
    folder = root / "experiments" / PROJECT
    b = read(root, PROJECT)
    test = read(root, PROJECT, "fresh")["test"]
    if ((b["solvers"], b["readers"], b["layouts"], b["batch"], b["continued"],
         b["batches"], b["decisions"]) != ([17, 53], [17, 53, 79, 107], 8192, 16, 5, 512, 65536)
            or (test["sha256"], test["rows"], test["seed"], test["excludes"]) !=
            (b["test_sha"], b["layouts"], 8056631, 242712)
            or not test["all_tied"] or len(b["timing"]) != 2 or len(b["diagnostics"]) != 2):
        raise ValueError("Unexpected frontier cohort or deployments")
    jobs, date = _receipts(folder, b)
    rows, pairs = list(_rows(b)), list(_comparisons(b))
    gain, full = rows[:2]
    failed = [label for key, label in (("accuracy", "accuracy margin"), ("work", "work limit"),
                                        ("speed", "throughput threshold")) if not b["gates"][key]]
    result = "met all three efficiency criteria" if not failed else "missed the " + " and ".join(failed)
    wins = [METHODS[m][0].lower() for m in FAMILY if b["secondary"][m]["superiority"]]
    secondary = ("The three secondary comparisons remain descriptive." if failed else
                 "Adjusted tests established higher strict accuracy against " + " and ".join(wins) + "." if wins else
                 "None of the three adjusted comparisons established superiority.")
    if not b["secondary"]["risk"]["superiority"]:
        secondary += " The advantage over estimated error risk remains uncertain."
    shared = sum(d["routing_overlap"]["both"]["n"] for d in b["diagnostics"])
    slots = b["batches"] * b["continued"] * len(b["readers"]) * len(b["solvers"])
    width = ", ".join(f"{r['ms']:.1f} ms for {r['name'].lower()}" for r in rows[3:5])
    docs = {"Protocol": "PLAN.md", "Cohort": "evidence/fresh.json", "Live methods": "paths.py",
            "Scoring": "report.py", "Job receipts": "evidence/allocation.psv"}
    replay = ""
    if (folder / "evidence/slots.json").is_file():
        replay = _replay(root, b)
        docs.update({"One-slot protocol": "SLOTS.md", "One-slot replay": "evidence/slots.json"})
    for seed, job in zip(b["solvers"], jobs):
        docs[f"Solver {seed} · job {job}"] = f"evidence/jobs/{job}/score.json"
    card = record(PROJECT, "frontier", "Depth versus more starts",
        "Can we preserve full-depth accuracy within 0.10 percentage points while spending half the solver work? Would more short attempts do better?",
        "Start eight attempts per maze. At step 42 a reader chooses an early answer. Forecast how often extra steps would correct it or spoil it. Continue the eight states for the five highest net gains in each batch of 16. Rank all 24 grids from steps 42, 84 and 168 on those five mazes. Keep the other eleven early answers.",
        "No new training. Two continued EBR solvers use four separate readers trained for 9,600 updates in job 9682669. Each deployment uses one reader. Job 9707276 fitted a policy per reader on 16,384 earlier panels. Its forecasts use 20 early features including confidence, energy and disagreement.",
        "8,192 new generated mazes. Average eight deployments equally and resample 512 intact batches 20,000 times. Time each policy separately on 24 paired development batches per GH200. Milliseconds per maze average both solvers and measure throughput at batch size 16.",
        f"Expected gain {result}. Strict accuracy was {gain['strict']:.3f}% versus {full['strict']:.3f}% at full depth.",
        f"Expected gain used {100*b['work_ratio']:.2f}% of the solver updates, with {b['speedup'][0]:.3f}× and {b['speedup'][1]:.3f}× throughput on solvers 17 and 53. "
        f"Gain and risk shared {shared:,} of {slots:,} continuation choices across fits. {secondary} "
        f"Mean times were {gain['ms']:.1f} ms for gain, {width}.{replay}",
        "The efficiency test allows a small accuracy loss. A pass requires the lower 95% limit above −0.10 pp, at most half the solver work and at least 1.5× throughput per solver. Intervals describe new batches with these fixed models. Every maze admits multiple shortest paths, so exact agreement measures a different outcome. Wider batches and compact continuations can change floating-point results even with matched draws.",
        "Unsupported" if failed else "Supported", b["layouts"], ["gain", "full"], rows, pairs,
        "gain risk width depth routing ebr reader strict availability ms bootstrap primary" + (" replay" if replay else ""), docs)
    card.update(date=date, folder=PROJECT, jobs=jobs)
    if not (folder / "OUTCOMES.md").is_file():
        card["sources"].pop("Results")
    card["sources"]["Forecast fitting"] = "experiments/marginal_value/VALUE.md"
    return card
