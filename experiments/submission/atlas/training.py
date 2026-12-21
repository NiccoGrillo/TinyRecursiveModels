"""Traceable training plots for the offline atlas. Only admitted fits are read.

Read the study reporters' completion lists, match stored receipts and use the
logged update windows as-is. Do not copy model outputs or example-level data.
"""
import hashlib
import json
import math
from pathlib import Path


def _read(path):
    return json.loads(path.read_bytes())


def _check(condition, path):
    if not condition:
        raise ValueError(f"Inconsistent training records in {path}")


def _digest(path, expected):
    _check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, path)


def _rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def _trace(root, path, job, name, rows, steps):
    previous = 0
    for row in rows:
        _check(row["step"] > previous and row["step"] - previous == row["updates"], path)
        previous = row["step"]
    _check(rows and previous == steps, path)
    return dict(name=name, source=path.relative_to(root).as_posix(), job=str(job)), rows


def _plot(traces, title, description, y, metric, note, *, panel=None):
    lines = []
    for meta, rows in traces:
        points = [[r["step"], metric(r[panel] if panel else r)]
                  for r in rows if not panel or panel in r]
        _check(points and all(math.isfinite(v) for _, v in points), meta["source"])
        lines.append(dict(**meta, points=points))
    _check(0 < len(lines) <= 8, title)
    return dict(title=title, description=description, x="Updates", y=y, lines=lines, note=note)


def _generator_traces(root, study, original=None):
    folder = root / "experiments" / study / "evidence"
    report = _read(folder / "training.json")
    initial = study == "paired_generation"
    budget = study == "revision_budget"
    fits = report["fits"]
    if initial:
        records = [(str(f["seed"]), f["arm"], f) for f in fits]
    else:
        records = [(s, a, f) for s, arms in fits.items() for a, f in arms.items()]
    traces = []
    for seed, arm, fit in sorted(records):
        job = str(fit["job"])
        folder_fit = folder / "jobs" / job
        if initial:
            folder_fit = folder_fit / seed / job
        else:
            ledger = report["ledger" if study == "recovery_generator" else "accounting"]
            _check(job in ledger["completed_seconds"], folder / "training.json")
        if budget:
            folder_fit = folder_fit / arm / job
            _check(fit["prefix"] == report["originals"][seed][arm]["schedule"], folder_fit)
        receipt = fit
        if original:
            # The budget study also sealed the earlier 8k logs.
            receipt = original[seed][arm]
            _check(all(receipt[k] == fit[k] for k in ("checkpoint", "job", "schedule", "config")), folder_fit)
        for key, file in (("log", "train.jsonl"), ("done", "done.json"), ("config", "config.json")):
            if key in receipt:
                _digest(folder_fit / file, receipt[key])
        done = _read(folder_fit / "done.json")
        _check((str(done["seed"]), done["arm"], done["ema_sha"], done["schedule_sha"]) ==
               (seed, arm, fit["checkpoint"], fit["schedule"]), folder_fit)
        _check(done["config"] == _read(folder_fit / "config.json"), folder_fit)
        path = folder_fit / "train.jsonl"
        rows = _rows(path)
        panels = {str(r["step"]): r["dev"] if initial else dict(dev=r["dev"], reserved=r["reserved"])
                  for r in rows if "dev" in r}
        _check(done["development"] == panels, path)
        if initial:
            _check(rows[-1]["dev"] == fit["dev"], path)
        else:
            _check(panels.keys() == fit["checks"].keys(), path)
            for step, pair in panels.items():
                for group, values in pair.items():
                    check = fit["checks"][step][group]
                    _check(check["selected"] == values["selected"] and
                           check["added"] == values["added"], path)
        label = "No history" if arm == "none" else arm.title()
        steps = done["steps"]
        name = f"{label} · {seed} · {steps / 1000:g}k"
        traces.append(_trace(root, path, job, name, rows, steps))
    return traces


def _natural(traces, editor=False):
    if editor:
        description = ("On 256 ordinary development layouts, how many more answers does the reader "
                       "get right when four edits join the four original proposals?")
        note = ("Few originals fail together here. The final evaluation keeps eight originals, "
                "so a good draft has fewer opportunities to help.")
    else:
        description = ("On 256 ordinary development layouts, compare four modified fresh starts "
                       "with four ordinary fresh starts. Both pools keep the same four original answers.")
        note = ("Each point counts rescues minus harms after selection. Small changes on these "
                "reused layouts give weak evidence about the relative value of two histories.")
    return _plot(traces, "Net gains on ordinary development layouts", description,
                 "Extra layouts solved", lambda d: d["selected"] - d["base_selected"], note, panel="dev")


def _editor(traces, longer=False):
    context = ("Each longer run starts from scratch on the same initial draws. Its learning rate "
               "decays over twice as many updates." if longer else
               "The two inputs are the anchor alone or the anchor with a peer. Both workers "
               "learn to make small edits to an existing answer.")
    return [
        _plot(traces, "Editor training loss",
              "The objective rewards matching a verified target grid and ranking necessary edits "
              "above unnecessary ones. Each point averages the preceding update window.",
              "Mean loss", lambda r: r["loss"], context),
        _plot(traces, "When all four original answers fail",
              "Count layouts where at least one of four edits supplies a valid solution among "
              "128 deliberately chosen failures per solver.",
              "Layouts with a new solution", lambda d: d["added"],
              "Both designs keep improving on these hard cases. An available solution still needs "
              "to win selection, and these cases are overrepresented here.", panel="reserved"),
        _natural(traces, editor=True),
    ]


def _generators(traces, hints):
    if hints:
        loss = _plot(traces, "Temporary hint training loss",
                     "The model learns where to intervene, how to change the input and which "
                     "action to choose. Points average each logged window.",
                     "Mean loss", lambda r: r["loss"],
                     "The objective subtracts the expected benefit of acting. Its value can "
                     "fall below zero even when some answers are wrong.")
        hard = _plot(traces, "Can hints recover first-wave failures?",
                     "On 128 reserved layouts per solver where every original failed, compare "
                     "the answers returned with hints against ordinary fresh attempts.",
                     "Extra layouts solved", lambda d: d["failed_selected"] - d["failed_base_selected"],
                     "The private control also learns to recover failures. A positive curve alone "
                     "cannot establish that reading two earlier histories helped.", panel="reserved")
    else:
        loss = _plot(traces, "Starting displacement training loss",
                     "The generator learns a change to the starting state from intermediate "
                     "and final grid losses plus credit for its chosen action.",
                     "Mean loss", lambda r: r["loss"],
                     "The training mix favors hard layouts. Compare the development curves to "
                     "see whether changing the starts helps the final decision.")
        hard = _plot(traces, "Do the new starts improve individually?",
                     "Match each of four changed starts to an ordinary twin with the same noise "
                     "on each of 256 development layouts. Subtract spoiled attempts from repairs.",
                     "Net successful attempts", lambda d: d["challenger_wins"] - d["challenger_losses"],
                     "These are individual attempts. The reader can already have a valid option "
                     "from another start on the same layout.", panel="dev")
    return [loss, hard, _natural(traces)]


def _readers(root, ablations=False):
    experiments = root / "experiments"
    if ablations:
        receipt = _read(experiments / "reader_challenge/evidence/report.json")["fit"]
        job = str(receipt["job"])
        folder = experiments / "replication/evidence/jobs" / job / "train" / job
        arms = {"no_energy": "No energy", "patch": "Patch"}
        description = ("Patch looks at local neighborhoods and summary statistics. No energy "
                       "uses the deeper reader with the solver’s energy input removed.")
        panel = "eight early proposals"
        note = ("No energy can initially miss many correct options before learning to select "
                "well. Patch also has access to energy, so these fits differ in more than depth.")
    else:
        base = experiments / "history_control/evidence"
        receipt = _read(base / "training.json")
        job = str(receipt["job"])
        folder = base / "jobs" / job
        arms = {"private": "Private", "joint": "Joint"}
        description = ("Private scores one proposal at a time. Joint also sees group votes "
                       "and summaries of how proposals evolved.")
        panel = "eight proposals at three depths"
        note = ("Most runs reach very few selection errors. The timing varies by seed, and "
                "early differences can disappear by the end of training.")
    _digest(folder / "done.json", receipt["sha"])
    path = folder / "train.jsonl"
    rows = _rows(path)
    traces = []
    for fit in _read(folder / "done.json")["fits"]:
        seed, arm = fit["seed"], fit["arm"]
        if arm not in arms:
            continue
        run = [r for r in rows if r["seed"] == seed and r["arm"] == arm]
        if "checks" in fit:
            _check([[r["step"], r["dev"]] for r in run if "dev" in r] == fit["checks"], path)
        else:
            _check(run[-1]["dev"] == fit["dev"], path)
        traces.append(_trace(root, path, job, f"{arms[arm]} · {seed}", run, fit["steps"]))
    return [
        _plot(traces, "Training the answer reader",
              description + " Each point averages the preceding update window.",
              "Mean loss", lambda r: r["mean"][0],
              "Training rewards recognizing valid answers and ranking them above mistakes. "
              "The same training examples are used within each seed."),
        _plot(traces, "How often does the reader miss an available answer?",
              f"Check {panel} on each of 512 development layouts. Count cases with a valid "
              "proposal where the reader still returns an invalid answer.",
              "Missed solutions", lambda d: d["available"] - d["selected"], note, panel="dev"),
    ]


def _allocation(root):
    base = root / "experiments/marginal_value/evidence"
    report = _read(base / "report.json")
    _check(report["policy_bytes_equal"], base)
    # Both solver jobs saved the same fitted policies. Display one copy.
    seed, receipt = min(report["jobs"].items())
    job = str(receipt["job"])
    path = base / "jobs" / job / seed / job / "policy.json"
    _digest(path, receipt["policy_sha"])
    policy = _read(path)
    result = []
    for key, title, target in (
        ("wrong", "Predicting an incorrect early answer", "whether the early answer is wrong"),
        ("rescue_if_wrong", "Predicting a rescue", "whether extra computation fixes a wrong answer"),
    ):
        lines = []
        for seed, models in zip(policy["seeds"], policy["policies"], strict=True):
            losses = models[key]["heldout_nll"]
            if losses is None:
                continue
            points = [[x, v] for x, v in zip(policy["penalties"], losses, strict=True)]
            _check(all(math.isfinite(v) for _, v in points), path)
            _check(min(points, key=lambda p: p[1])[0] == models[key]["penalty"], path)
            lines.append(dict(name=f"Reader · {seed}", points=points,
                              source=path.relative_to(root).as_posix(), job=job))
        if lines:
            result.append(dict(
                title=title, x="L2 penalty", y="Held-out log loss", lines=lines,
                description=f"Logistic regression predicts {target}. Each penalty is tested on "
                            f"held-out batches across {policy['folds']} folds of the training bank.",
                note="Lower loss selects the penalty for each reader. These points compare "
                     "regularization strengths. The allocation study saved no optimizer trace "
                     "and too few harms occurred to tune a harm predictor."))
    return result


def training(root: Path) -> dict:
    """Build the study tabs from the repository root, without running a model."""
    original = _read(root / "experiments/revision_budget/evidence/training.json")["originals"]
    editor = _generator_traces(root, "answer_revision", original)
    longer = _generator_traces(root, "revision_budget")
    return dict(
        editor=_editor(editor),
        budget=_editor(editor + longer, longer=True),
        hints=_generators(_generator_traces(root, "recovery_generator"), hints=True),
        initial=_generators(_generator_traces(root, "paired_generation"), hints=False),
        reader=_readers(root),
        ablations=_readers(root, ablations=True),
        allocation=_allocation(root),
    )
