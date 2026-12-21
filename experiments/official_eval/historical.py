"""Recover full-set Maze-Hard scores and synchronized times from 19 December.

The original study's primary endpoint and the percentages embedded in its
timing table both exclude 192 mazes. Only secondary.retrospective includes
every row. Timing covers both passes through the full set in every job.
"""
import hashlib
import json
import math
from pathlib import Path


SOURCE = "experiments/alternative_descent/evidence/original.json"
TEST = "5120d52088fb3f8036e62e90103808a79ba58847d8601f9451f40991b0903a62"
RELEASE = "812d1092870f30a7becc169a3526ec43b0c48a532107f69cd3cca2c8feb87cde"
ARMS = {
    "released": ("EBR · public weights", (0,), "Run five independent attempts."),
    "serial": ("EBR · continued on the original mazes", (17,), "Run five independent attempts."),
    "width": ("EBR · learned directions", (17, 53),
              "Twice per pass, branch the state into three copies. Keep one unchanged and perturb "
              "two along a learned direction. Run two steps on each, then merge their information."),
    "opposed": ("EBR · opposing symbol predictions", (17, 53),
                "Twice per pass, create three copies. Retain one and move the others toward opposing "
                "predictions for the two leading symbols. Run two steps on each, then merge their information."),
}


def _require(ok, reason):
    if not ok:
        raise ValueError(f"Historical Maze-Hard evidence: {reason}")


def _timing(folder, run, report):
    job = folder / run["job"]
    receipt = json.loads((job / "predict.json").read_text())
    device = json.loads((job / "environment.json").read_text())
    _require(device["gpu"].startswith("NVIDIA GH200"), "unexpected GPU")
    for k in ("job", "arm", "mode", "seed", "model", "ema_sha", "outcomes_sha"):
        _require(receipt[k] == run[k], f"job mismatch for {k}")
    for k in ("test_sha", "draw_seeds", "code", "batch", "scorer_sha", "rng"):
        _require(receipt[k] == report[k], f"protocol mismatch for {k}")
    _require(receipt["release_sha"] == RELEASE and receipt["rows"] == 1000 and
             receipt["starts"] == 5 and receipt["budgets"] == [168, 336], "wrong inputs or budget")
    digest = hashlib.sha256((job / "outcomes.npz").read_bytes()).hexdigest()
    _require(digest == receipt["outcomes_sha"], "outcomes changed")
    if run["arm"] == "released":
        _require(receipt["ema_sha"] == RELEASE and receipt["recipe"] == "released", "wrong release")
    else:
        fit = folder / run["model"]
        done = json.loads((fit / "done.json").read_text())
        cfg = json.loads((fit / "config.json").read_text())
        _require(receipt["recipe"] == "original" and cfg["curriculum"] == "original_targets_v1"
                 and cfg["batch"] == 24 and cfg["steps"] == done["steps"] == 8000
                 and cfg["release"] == RELEASE and cfg["train_source"] == receipt["train_sha"]
                 and all(done[k] == receipt[k] for k in ("arm", "seed", "ema_sha", "schedule_sha")),
                 "wrong continuation")
    point = run["five_start_points"][1]
    branches = run["arm"] in ("width", "opposed")
    depth = 272 if branches else 336
    _require(point["budget"] == 336 and point["charged_steps"] == 1680
             and point["endpoint_energies"] == 5 and point["sequential_steps_per_start"] == depth
             and point["exchanges"] == (80 if branches else 0), "wrong inference work")
    seconds = sum(t[1] for key in ("core_seconds", "selector_seconds") for t in receipt[key])
    _require(seconds > 0 and math.isclose(seconds, receipt["seconds_by_budget"][1])
             and math.isclose(seconds, point["seconds"])
             and math.isclose(seconds * 1000 / 2000, point["ms_per_puzzle"]), "timing mismatch")
    return seconds


def historical(root):
    """Return one row per method, averaging over noise draws and independent fits."""
    path = Path(root) / SOURCE
    report = json.loads(path.read_text())
    endpoint = report["secondary"]["retrospective"]
    _require(report["recipe"] == "original" and report["test_sha"] == TEST and
             report["batch"] == 20 and report["draw_seeds"] == [12341, 57251], "wrong replay")
    _require(endpoint["metric"] == "exact" and endpoint["first_row"] == 0 and
             endpoint["puzzles"] == 1000 and endpoint["starts"] == 5 and endpoint["budget"] == 336,
             "expected the full 1,000-row exact-match endpoint")
    rows = []
    for arm, (name, seeds, rule) in ARMS.items():
        score = endpoint["arms"][arm]
        runs = [r for r in report["runs"] if r["arm"] == arm and r["mode"] == "full"]
        _require(sorted(r["seed"] for r in runs) == list(seeds), "missing or repeated fit")
        counts = score["solved_by_draw"]
        _require(set(counts) == {str(s) for s in seeds} and all(len(v) == 2 for v in counts.values())
                 and all(0 <= n <= 1000 and type(n) is int for v in counts.values() for n in v),
                 "invalid decision counts")
        count = sum(sum(v) for v in counts.values())
        total = 1000 * 2 * len(runs)
        exact = 100 * count / total
        _require(math.isclose(exact, score["percent"]) and math.isclose(exact * 10, score["mean_solved"]),
                 "reported accuracy disagrees with all-row counts")
        seconds = sum(_timing(path.parent / "jobs", run, report) for run in runs)
        training = "Public EBR moving-average weights after 50,000 updates on 1,000 Maze-Hard training mazes."
        if arm != "released":
            training += (" Train for 8,000 more updates at batch 24 on those same mazes. Some initial "
                         "states use transformed views. All supervised steps use the original orientation.")
        if arm in ("width", "opposed"):
            rule += (" Each start uses eight passes of 34 sequential steps, or 42 counting all three "
                     "branches. The five starts require 80 learned merges in addition to the solver steps.")
        rule += " Return the lowest-energy of the five final grids and compare all 900 cells to the stored answer."
        repetition = ("One set of weights, two noise draws per maze." if len(runs) == 1 else
                      "Two sets of weights, two noise draws each per maze. Each run returns one answer.")
        caveat = ("Retrospective results on all 1,000 official mazes, including 192 previously examined. "
                  f"{repetition} "
                  "Timing averages synchronized solver and selection time on a GH200 at batch 20. "
                  "It excludes warm-up, diagnostic readouts and grading.")
        rows.append(dict(id="history_" + arm, name=name, training=training, rule=rule, starts=5,
                         depth=runs[0]["five_start_points"][1]["sequential_steps_per_start"],
                         total_steps=1680, ms=1000 * seconds / total, exact=exact, total=total,
                         count=count, source=SOURCE, caveat=caveat, puzzles=1000, batch=20,
                         jobs=[run["job"] for run in runs], fits=len(runs), draws=2))
    return rows
