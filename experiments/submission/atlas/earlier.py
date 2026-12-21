"""Read the earlier studies into the results atlas without running any models.

All rates are percentages. Counts describe the deployment unit of the row.
Differences may repeat a deterministic control to pair it with multiple fits.
The number of distinct puzzles remains the study's n.
"""
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean


def _check(test, reason):
    if not test:
        raise ValueError(f"Earlier studies: {reason}")


def _read(root, name):
    return json.loads((root / "experiments" / name / "evidence/report.json").read_text())


def _flat(items):
    return [v for group in items for v in group]


def _same(x, y, label):
    _check(isclose(x, y, abs_tol=1e-8), f"{label} differs from report ({x} vs {y})")


def _row(key, name, detail, n, counts, metric, pct, *, exact=None, available=None,
         ms=None, extra=None, order=None):
    _check(counts and all(type(v) is int and 0 <= v <= n for v in counts), f"{key} counts")
    count, total = sum(counts), n * len(counts)
    _same(100 * count / total, pct, key)
    out = dict(id=key, name=name, detail=detail, count=count, total=total)
    out[metric] = pct
    if exact is not None:
        _check(0 <= exact <= pct, f"{key} reference accuracy")
        out["exact"] = exact
    if available is not None:
        _check(pct <= available <= 100, f"{key} coverage")
        out["available"] = available
    if ms is not None:
        _check(isfinite(ms) and ms > 0, f"{key} time")
        out["ms"] = ms
    fields = dict(extra or {})
    if order:
        out["seeds"] = [100 * value / n for value in counts]
        fields["Order of results"] = order
    if fields:
        out["extra"] = fields
    return out


def _comparison(a, b, raw, detail, *, once=False):
    """Use one count only when repeated fit outcomes have been checked identical."""
    def switches(key):
        v = raw[key]
        if isinstance(v, int):
            return v
        if once:
            _check(len(set(v)) == 1, "unequal repeated switch counts")
            return v[0]
        return sum(v)

    out = dict(a=a, b=b, delta=raw["change_pp"], wins=switches("gains"),
               losses=switches("losses"), detail=detail)
    low, high = raw["low_pp"], raw["high_pp"]
    if low is not None or high is not None:
        _check(low is not None and high is not None and low <= high, f"{a} vs {b} limits")
        out.update(low=low, high=high, level=95)
    return out


def _pairs(source, keys, detail):
    return [_comparison(*key.split("-"), source[key], detail) for key in keys]


def _study(folder, study_id, title, n, status, primary, rows, comparisons, *,
           question, change, protocol, training, finding, analysis, caveat, terms,
           links=None, sudoku=False):
    task, metric = ("Sudoku", "exact") if sudoku else ("Maze", "strict")
    lookup = {row["id"]: row for row in rows}
    _check(len(lookup) == len(rows) and n > 0, f"{study_id} methods")
    for result in comparisons:
        left, right = lookup[result["a"]], lookup[result["b"]]
        label = f"{study_id} {result['a']} vs {result['b']}"
        _same(left[metric] - right[metric], result["delta"], label)
        denom = max(left["total"], right["total"])
        _check(result["wins"] + result["losses"] <= denom, label)
        _same(100 * (result["wins"] - result["losses"]) / denom, result["delta"], label)
    _check((comparisons[0]["a"], comparisons[0]["b"]) == primary, f"{study_id} primary order")
    prefix = f"experiments/{folder}/"
    sources = {"Protocol": prefix + ("VALUE.md" if study_id == "allocation" else "PLAN.md"),
               "Results": prefix + "OUTCOMES.md", "Recorded values": prefix + "evidence/report.json"}
    sources.update(links or {})
    # UTC day of completed evaluation. The FPRM job pair crossed midnight.
    date = "2026-12-21" if study_id == "transfer" else "2026-12-20"
    return dict(id=study_id, date=date, task=task, title=title, n=n, metric=metric,
                question=question, change=change, protocol=protocol, training=training,
                finding=finding, analysis=analysis, caveat=caveat, status=status,
                primary=list(primary), rows=rows, comparisons=comparisons,
                sources=sources, terms=terms)


FIT_ORDER = "Solver 17 then 53, each with readers 17, 53, 79 and 107"
READERS = "Readers 17, 53, 79 and 107"
REPEAT = "experiments/replication/evidence/allocation.psv"
HISTORY = "experiments/history_control/evidence/report.json"
BRANCH = ("At steps 6, 10 and 14, copy the current board twice. Pick the blank with the "
          "smallest probability gap between its top two digits. Try one digit per copy "
          "for a single update, restore the puzzle and update again. The three parent "
          "boards and six children give nine complete answers.")


def _maze_row(key, name, detail, n, metrics, *, available=None, ms=None, extra=None,
              fixed=False):
    strict = metrics["strict"]["accuracy"][key]
    exact = metrics["exact"]["accuracy"][key]
    counts = _flat(strict["by_fit"])
    _check(len(counts) == 8, f"{key} solver-reader pairings")
    _same(100 * sum(_flat(exact["by_fit"])) / (8 * n), exact["pct"], key + " exact")
    if fixed:
        _check(all(len(set(group)) == 1 for group in strict["by_fit"]), "fixed choices differ")
    return _row(key, name, detail, n, counts, "strict", strict["pct"],
                exact=exact["pct"], available=available, ms=ms, extra=extra,
                order=None if fixed else FIT_ORDER)


def _history(root):
    d = _read(root, "history_control")
    n, metrics = d["primary"]["puzzles"], d["metrics"]
    _check(n == 16384 and d["efficiency_pass"] and not d["mechanism_pass"], "reader criteria")
    _check(d["reader_seeds"] == [17, 53, 79, 107] and d["solver_seeds"] == [17, 53], "reader fits")
    strict = metrics["strict"]
    names = {
        "short": ("Reader at 42", "Score eight answers separately using spatial features, symbol counts and energy."),
        "archive": ("Energy across depths", "Return the lowest-energy grid among all 24 readings at steps 42, 84 and 168."),
        "early": ("Energy at 42", "Use the lowest solver energy among the original eight early grids."),
        "terminal": ("Final energy", "Use only the last eight answers at step 168."),
        "private": ("Reader across depths", "Apply the same individual reader to all 24 grids."),
        "joint": ("Linked histories", "Read a trajectory’s three grids together and pool those histories across attempts."),
        "ownvotes": ("Own history and votes", "Combine each trajectory’s history with how often each symbol appeared at each cell."),
        "own": ("Own history", "Keep each trajectory’s three readings together without showing the other attempts."),
        "votes": ("Anonymous votes", "Show symbol frequencies by cell and time without linking attempts across time."),
    }
    rows = []
    for key, (name, detail) in names.items():
        early = key in ("short", "early")
        pool = "available_42" if early else "available"
        available = None if key == "terminal" else strict["accuracy"][pool]["pct"]
        timing = d["timing_ms"]
        ms = fmean(t[key] for t in timing) if key in timing[0] else None
        rows.append(_maze_row(key, name, detail, n, metrics, ms=ms, available=available,
                              fixed=key in ("archive", "early", "terminal"),
                              extra={"Solver updates": "336" if early else "1,344",
                                     "Eligible grids": "8" if early or key == "terminal" else "24"}))
    keys = ("short-archive", "short-early", "short-terminal", "short-private", "private-archive",
            "archive-terminal", "joint-ownvotes", "joint-private", "joint-own", "joint-votes",
            "own-private", "ownvotes-votes", "joint-archive")
    contrasts = strict["contrasts"]
    _check(d["primary"] == contrasts["short-archive"] and d["mechanism"] == contrasts["joint-ownvotes"],
           "reader endpoints")
    comps = _pairs(contrasts, keys, "Eight matched deployments per maze. Intervals resample whole layouts.")
    return _study("history_control", "reader", "Reading early answers", n, "Supported",
                  ("short", "archive"), rows, comps,
                  question="Can a learned reader choose a better route before the solver finishes?",
                  change="Run eight EBR attempts. A small network scores each proposed route alongside the original maze. "
                         "The early policy stops at step 42. The energy baseline keeps solving to step 168.",
                  protocol="16,384 new generated mazes, two frozen solvers and four reader fits. "
                           "Each deployment uses one reader. Energy decisions repeat across fits. "
                           "Timings average synchronized batches of 16 on one GH200.",
                  training=f"Job {d['training']['job']} trained five reader designs from scratch for 9,600 updates "
                           "on 16,384 panels with correctness labels. Scoring jobs " +
                           ", ".join(sorted(d["testing_jobs"].values())) + ".",
                  finding=f"The early reader gained {comps[0]['delta']:.3f} points at one quarter of the solver work.",
                  analysis="At the same early depth, energy and the reader see identical proposals. "
                           "The gain comes from choosing among them. Running that same reader at full depth "
                           "still improves accuracy. Linking histories failed the separate consistency test across fits.",
                  caveat="The reader received extra supervision. These results apply to the generated maze distribution.",
                  terms=["ebr", "reader", "energy", "archive", "clock", "linked", "strict"],
                  links={"Training receipts": "experiments/history_control/evidence/training.json",
                         "Scoring jobs": "experiments/history_control/evidence/scoring.psv"})


def _ablations(root):
    d = _read(root, "reader_challenge")
    n = d["layouts"]
    _check(n == 16384 and d["decisions_per_arm"] == 8*n and not d["beats_all_cheap"]
           and not d["gates"]["patch_by_reader"] and d["private_slot_changes"] == 0, "ablations")
    names = {
        "private": ("Full reader", "Score local patterns at several scales, symbol counts and energy."),
        "patch": ("Local patches", "Add 3 × 3 filters to counts and energy. Pool the local responses across the grid."),
        "no_energy": ("Without energy", "Retrain the full reader without solver energy, including during duplicate removal."),
        "no_counts": ("Without counts", "Remove explicit symbol counts while retaining spatial features and energy."),
        "neither": ("Spatial features only", "Remove explicit counts and energy from the multiscale reader."),
        "combined": ("Counts and energy", "Combine changes in symbol counts with the solver’s energy."),
        "histogram": ("Symbol transitions", "Add counts for every input and output symbol pair, ignoring location."),
        "counts": ("Counts only", "Score how the number of each symbol changes from input to proposed answer."),
        "calibrated": ("Calibrated energy", "Fit a nonlinear score using the clock and solver energy."),
        "native": ("Minimum energy", "Return the lowest-energy grid at step 42."),
        "mode": ("Most frequent grid", "Count exact copies of each grid and break ties with lower energy."),
    }
    rows = []
    for key, (name, detail) in names.items():
        x = d["scores"][key]
        timing = d["fit"]["selector"][key]
        counts = _flat(x["by_fit"])
        _check(sum(counts) + x["overlooked"] == 4*sum(d["available_by_solver"]), "reader misses")
        rows.append(_row(key, name, detail, n, counts, "strict", x["strict_pct"],
                         exact=x["exact_pct"], available=d["available_pct"],
                         order=None if key in ("native", "mode") else FIT_ORDER,
                         extra={"Selector only": f"{timing['ms_per_layout']:.4f} ms per maze",
                                "Available answers missed": f"{x['overlooked']:,}",
                                "Success on mixed panels": f"{x['mixed_pct']:.3f}%",
                                "Connected parameters": f"{timing['connected_parameters']:,}"}))
    keys = ["private-patch", "patch-combined", "patch-histogram", "no_energy-native",
            "no_energy-neither", "combined-counts", "histogram-combined"]
    keys.extend("private-"+k for k in names if k not in ("private", "patch"))
    comps = _pairs(d["contrasts"], keys, "Same eight grids. Counts span both solvers and four matched reader fits.")
    no_energy = d["scores"]["no_energy"]
    return _study("reader_challenge", "ablations", "Which reader features help?", n, "Mixed",
                  ("private", "patch"), rows, comps,
                  question="Can a simpler selector match the full reader on the same answers?",
                  change="Hold the eight step-42 outputs fixed. Give each selector different evidence about a route, "
                         "from a single energy value to local image patches and larger spatial patterns.",
                  protocol="Replay the earlier 16,384 mazes with two solvers and four reader fits. "
                           "Only the time spent choosing an answer was measured here. See each method for that cost.",
                  training=f"Job {d['fit']['job']} trained eight alternatives for 9,600 updates on the original labels "
                           "and replayed the reader from job 9682669.",
                  finding=f"The full reader gained {comps[0]['delta']:.3f} points on average, but one patch fit beat it.",
                  analysis=f"Local patches improved on counts and energy alone. The multiscale reader trained without "
                           f"energy missed {no_energy['overlooked']} available solutions across {d['decisions_per_arm']:,} "
                           "decisions. It is the reader used in the FPRM transfer test.",
                  caveat="This diagnostic reused earlier test layouts. The planned claim required every reader seed "
                         "to improve on the patch model.",
                  terms=["ebr", "reader", "noenergy", "counts", "energy", "strict", "panel"],
                  links={"Original reader": HISTORY, "Training and scoring job": REPEAT})


def _transfer(root):
    d = _read(root, "family_transfer")
    n, clocks = d["layouts"], d["by_clock"]
    q = clocks["400"]
    strict = q["strict"]
    names = {
        "no_energy": ("Transferred reader", "Use the EBR-trained spatial reader without energy on eight FPRM candidates."),
        "consensus": ("Probability consensus", "Score each grid under the average cell probabilities of all eight aligned views."),
        "medoid": ("Most agreement", "Minimize the total number of cell disagreements with the eight complete grids."),
        "mode": ("Most frequent grid", "Return the whole grid that occurred most often."),
        "mean": ("Mean confidence", "Average the highest symbol probabilities on originally blank cells."),
        "logmean": ("Mean log confidence", "Average the logarithms of those probabilities, penalizing low confidence."),
        "weakest": ("Weakest cell", "Choose the best minimum confidence over originally blank cells."),
        "q": ("Halt score", "Use FPRM’s own estimate of whole-answer correctness."),
        "residual": ("Smallest residual", "Select the output closest to a fixed point of the solver."),
        "identity": ("Original orientation", "Take the solution from the input exactly as presented."),
        "neither": ("Spatial features only", "Transfer the reader without explicit counts or energy."),
        "counts": ("Counts only", "Transfer a reader using only changes in symbol counts and the clock."),
    }
    _check(n == 8192 and d["primary_pass"] and not d["failed_controls"] and not q["halted_batches"]
           and len(d["controls"]) == 8 and d["reader_seeds"] == [17, 53, 79, 107], "transfer design")
    rows, comps = [], []
    for key, (name, detail) in names.items():
        score = strict["policies"][key]
        counts = score["solved"]
        _check(len(counts) == len(score["overlooked"]) and
               all(a+b == strict["available"] for a, b in zip(counts, score["overlooked"])),
               f"{key} transfer coverage")
        at100 = clocks["100"]["strict"]["policies"][key]["pct"]
        rows.append(_row(key, name, detail, n, counts, "strict", score["pct"],
                         exact=q["exact"]["policies"][key]["pct"], available=100*strict["available"]/n,
                         order=READERS if len(counts) == 4 else None,
                         extra={"Strict at 100 steps": f"{at100:.3f}%",
                                "Misses per deployment": ", ".join(map(str, score["overlooked"]))}))
        if key != "no_energy":
            result = strict["no_energy_minus"][key]
            if key in d["controls"]:
                _check(result["criterion"], f"transfer versus {key}")
            comps.append(_comparison("no_energy", key, result,
                          "Each of the four readers is paired with the same control on each maze. "
                          "Intervals resample batches of 16." if len(counts) == 1 else
                          "Four paired fits evaluated on identical FPRM proposals."))
    _check(max(d["controls"], key=lambda k: strict["policies"][k]["pct"]) == "consensus",
           "strongest fixed control")
    fit = d["sources"]["config"]["fit"]
    jobs = " and ".join(x["job"] for x in d["sources"]["halves"])
    return _study("family_transfer", "transfer", "A different maze solver", n, "Supported",
                  ("no_energy", "consensus"), rows, comps,
                  question="Can a reader trained on EBR answers pick good FPRM answers without refitting?",
                  change="Run FPRM on four rotations with and without reflection. Map all eight outputs back "
                         "to the original coordinates and score each whole grid alongside the puzzle.",
                  protocol="8,192 new generated mazes in 512 batches. All views ran 400 updates. "
                           "Only grids from that step enter the main comparison. Collection time covers multiple "
                           "selectors together, so no standalone speed comparison is available.",
                  training=f"The released FPRM checkpoint at step 78,120 generated the grids. Four readers from job "
                           f"{fit} reached 9,600 updates on EBR answers alone. Evaluation jobs {jobs}.",
                  finding=f"The transferred reader beat all eight fixed rules, including consensus by {comps[0]['delta']:.3f} points.",
                  analysis=f"The reader selected a valid route on {rows[0]['strict']:.3f}% of decisions. "
                           f"It matched the supplied route on {rows[0]['exact']:.3f}%, versus "
                           f"{q['exact']['policies']['identity']['pct']:.3f}% for the original orientation. "
                           "These mazes admit many shortest paths. The two targets reward different choices.",
                  caveat="This tests transfer between solvers on the same generated task. Neither cross-task transfer "
                         "nor official benchmark performance was measured.",
                  terms=["fprm", "ebr", "noenergy", "consensus", "strict", "exact", "identity"],
                  links={"Reader training": "experiments/reader_challenge/evidence/report.json",
                         "Evaluation jobs": "experiments/family_transfer/evidence/allocation.psv"})


_POLICIES = {
    "short": ("Stop at 42", "Return the reader’s favorite among eight step-42 answers."),
    "full": ("Extend every maze", "Run all eight attempts to step 168 and rank the 24 grids saved at 42, 84 and 168."),
    "reader": ("Reader priority", "Continue the five mazes whose winning answers received the lowest reader scores."),
    "energy": ("Energy priority", "Continue the five mazes with the highest minimum energy. The reader chooses the final answer."),
    "gain": ("Predicted gain", "Estimate the chance of a rescue minus the chance of spoiling an early success."),
    "risk": ("Predicted error", "Continue the five mazes most likely to have an incorrect early answer."),
    "depth": ("Eight starts to 84", "Continue every maze to 84 and rank both sets of eight answers."),
    "wide": ("Sixteen starts", "Spend 672 updates on sixteen independent starts ending at step 42."),
    "narrow": ("Four starts to 84", "Rank four starts at two depths with the same total work as eight early attempts."),
}


def _routing(root, allocation):
    folder = "marginal_value" if allocation else "live_budget"
    d = _read(root, folder)
    study = d if allocation else d["main"]
    n = d["n"] if allocation else study["layouts"]
    _check(n == 8192 and study["batches"] == 512, "routing cohort")
    metrics = study["metrics"]
    strict = metrics["strict"]
    if allocation:
        _check(d["policy_bytes_equal"] and not d["primary_pass"] and not d["gates"]["risk"],
               "gain and risk criteria")
        timing = [d["jobs"][s]["timing"] for s in ("17", "53")]
        names = ("gain", "risk", "reader", "energy", "short", "full")
        keys = ("gain-risk", "gain-reader", "gain-energy", "gain-full", "gain-short",
                "risk-short", "reader-short", "energy-short")
    else:
        _check(not study["efficiency_pass"] and not study["gates"]["accuracy"]
               and study["gates"]["speed"] and study["gates"]["work"], "depth criteria")
        timing = [t["standalone"] for t in study["timing"]]
        names = ("reader", "full", "wide", "energy", "depth", "short", "narrow")
        keys = ("reader-full", "reader-energy", "reader-wide", "reader-depth", "reader-short",
                "wide-depth", "full-short", "narrow-short", "energy-full", "energy-wide")
    rows = []
    for key in names:
        extra = {"Mean solver updates": f"{d['descents'][key]:,}"}
        available = None
        if not allocation:
            available = strict["available"][key]["pct"]
            extra["Available answers missed"] = f"{strict['overlooked'][key]:,}"
        rows.append(_maze_row(key, *_POLICIES[key], n, metrics, available=available,
                              ms=fmean(t[key]["ms_per_layout"] for t in timing), extra=extra))
    _check(study["primary"] == strict["contrasts"][keys[0]], "routing endpoint")
    comps = _pairs(strict["contrasts"], keys,
                   "Live decisions across eight solver and reader pairings. Intervals keep each batch of 16 intact.")
    jobs = " and ".join(sorted({d["jobs"][s]["job"] for s in ("17", "53")}))
    protocol = ("8,192 new generated mazes, two continued EBR checkpoints and four reader fits. "
                "Synchronized GH200 batch timings include solving, compacting and final selection.")
    change = ("Start eight attempts per maze. At step 42 choose five of every 16 mazes to continue "
              "to step 168. Keep the early answer for the other eleven. A single reader ranks "
              "the available grids on every maze.")
    links = {"Reader training": HISTORY, "Evaluation jobs": f"experiments/{folder}/evidence/allocation.psv"}
    if allocation:
        return _study(folder, "allocation", "Predicting the value of more steps", n, "Unsupported",
                      ("gain", "risk"), rows, comps,
                      question="Is predicted improvement a better reason to continue than predicted error?",
                      change=change + " The gain rule also estimates how often extra work rescues or spoils an answer.",
                      protocol=protocol + " The four routing rules each average 651 solver updates per maze.",
                      training=f"Job {jobs} fitted the allocation rules on 16,384 panels already used for reader training. "
                               "Both use the same 20 features of confidence, energy and agreement.",
                      finding=f"The observed gain over risk was {comps[0]['delta']:.3f} points. The interval included zero.",
                      analysis=f"The two rules disagreed on correctness only {comps[0]['wins'] + comps[0]['losses']} "
                               f"times in {rows[0]['total']:,} decisions. Gain reached {rows[0]['strict']:.3f}% "
                               f"at {rows[0]['ms']:.2f} ms per maze. Full depth reached {rows[-1]['strict']:.3f}% "
                               f"at {rows[-1]['ms']:.2f} ms.",
                      caveat="The gain rule’s advantage over simpler priority scores did not extend reliably "
                             "to the fitted error predictor. Near-equal results do not prove equivalence.",
                      terms=["ebr", "reader", "routing", "gain", "risk", "priority", "strict"], links=links)
    return _study(folder, "depth", "Where to spend more steps", n, "Unsupported",
                  ("reader", "full"), rows, comps,
                  question="Can the reader’s own score preserve full-depth accuracy on half the work?",
                  change=change, protocol=protocol + " This comparison uses the two continued solvers only.",
                  training=f"Jobs {jobs} used the frozen individual readers from job 9682669. "
                           "No extra allocation model was trained.",
                  finding="Routing met the speed and work targets but missed the accuracy target.",
                  analysis=f"Reader priority used {100 * study['work_ratio']:.2f}% of full solver work. "
                           f"The lower limit of {comps[0]['low']:.3f} points fell below the required −0.10. "
                           "Sixteen short starts ran faster with similar accuracy and greater peak memory.",
                  caveat="A low score can signal a difficult maze without predicting that more steps will help. "
                         "Timings describe batch throughput on the measured device.",
                  terms=["ebr", "reader", "routing", "width", "depth", "priority", "strict"], links=links)


def _grid(root):
    d = _read(root, "grid_reader")
    n, counts, ms = d["test"], d["count"], d["ms_per_board"]
    _check(n == 32768 and not d["primary_pass"] and d["work"] == 26, "Sudoku selector")
    names = {
        "grid": ("Board reader", "Score each grid with the puzzle, time, symbol counts and mean confidence."),
        "scalar": ("Fitted confidence", "Learn from mean and minimum confidence, halt score and parent time."),
        "mean": ("Mean confidence", "Average the winning digit probabilities on originally blank cells."),
        "minimum": ("Weakest cell", "Choose the board with the strongest least-confident blank."),
        "halt": ("Halt score", "Use the solver’s learned estimate of whole-board correctness."),
        "vote": ("Most frequent board", "Count exact repeats and break ties with mean confidence."),
        "serial26": ("Serial 26", "Spend all 26 updates on one trajectory and return its last answer."),
        "serial16": ("Serial 16", "Return the final grid at the released model’s usual horizon."),
    }
    rows, comps = [], []
    for key, (name, detail) in names.items():
        fit_counts = [counts[key+s] for s in ("17", "53")] if key in ("grid", "scalar") else [counts[key]]
        _check(len(set(fit_counts)) == 1, "different Sudoku fit results")
        serial = key.startswith("serial")
        time = ms[key[6:]] if serial else ms["branch"] if key == "grid" else None
        avail = counts[key] if serial else counts["available"]
        rows.append(_row(key, name, detail, n, fit_counts[:1], "exact", d["accuracy_pct"][key],
                         available=100*avail/n, ms=time,
                         extra={"Solver updates": "16" if key == "serial16" else "26",
                                "Boards considered": "1" if serial else "9"}))
        if key in ("grid", "scalar"):
            rows[-1]["seeds"] = [100*v/n for v in fit_counts]
            rows[-1]["extra"]["Order of results"] = "Fits 17 and 53, each puzzle counted once"
        if key != "grid":
            comps.append(_comparison("grid", key, d["grid_minus"][key],
                         "Identical outcomes across the two fits. Each puzzle counts once.", once=True))
    _check(counts["grid17"] == counts["scalar17"] == counts["mean"] == counts["available"],
           "Sudoku coverage ceiling")
    return _study("grid_reader", "sudokureader", "Choosing a Sudoku board", n, "Unsupported",
                  ("grid", "scalar"), rows, comps, sudoku=True,
                  question="Does a spatial reader choose more correct boards than simple confidence?",
                  change=BRANCH,
                  protocol="32,768 held-out puzzles from the Sudoku-Extreme training file. "
                           "Timings use batches of 64 on one GH200 and include generation. "
                           "Only the seed 17 board reader and serial controls were timed.",
                  training=f"Job {d['job']} froze TRM at checkpoint 16,275. It fitted new Sudoku readers "
                           "for 4,800 updates on 32,768 separate boards, using seeds 17 and 53.",
                  finding="Both trained selectors and mean confidence found every available correct board.",
                  analysis=f"The nine-board search contained a solution on {counts['available']:,} puzzles. "
                           f"It beat 26 serial updates by {d['grid_minus']['serial26']['change_pp']:.3f} points. "
                           "The search explains the improvement. The fitted board reader added no observed gain.",
                  caveat="The frozen solver’s exposure to this training file is unknown. This internal split "
                         "does not measure performance on the official test.",
                  terms=["trm", "reader", "branch", "margin", "confidence", "availability", "exact"],
                  links={"Independent regrade": "experiments/grid_reader/evidence/regrade.json",
                         "Evaluation job": "experiments/grid_reader/evidence/allocation.psv"})


def _sudoku(root):
    d = _read(root, "branch_controls")
    x = d["overall"]
    n, rates = x["n"], x["accuracy"]
    _check(n == 16384 and d["primary_pass"] and not d["broad_pass"], "generated Sudoku criteria")
    names = {
        "uncertainty": ("Uncertain blank", "Branch at the blank whose two leading digits are closest in probability."),
        "random": ("Random blank", "Pick each blank uniformly. Average three single runs without choosing among them."),
        "serial26": ("Serial 26", "Return the last board from one 26-update trajectory."),
        "hybrid": ("Two views with guesses", "Use two equivalent views for nine updates, then try two digits in each."),
        "views": ("Two views", "Keep 13 readings from each of two equivalent views and undo the transformations."),
        "alternating": ("Alternating guesses", "Try one digit at five times, alternating between first and second rank."),
        "archive": ("Serial archive", "Rank all 26 readings from the single trajectory by confidence."),
        "serial16": ("Serial 16", "Return the last board from a 16-update trajectory."),
    }
    rows = []
    for key, (name, detail) in names.items():
        time = d["timing"]["random0" if key == "random" else key]
        counts = ([rates[f"random{i}"]["solved"] for i in range(3)] if key == "random"
                  else [rates[key]["solved"]])
        extras = {"Solver updates": str(time["updates"]), "Eligible boards": str(time["candidates"]),
                  "Longest dependency": f"{time['serial_dependency']} updates"}
        for label, group in (("26 clues", "random26"), ("Filtered 24 clues", "high_search24")):
            extras[label] = f"{d['strata'][group]['accuracy'][key]['pct']:.3f}%"
        if key == "random":
            extras["Timing"] = "First random draw only"
        rows.append(_row(key, name, detail, n, counts, "exact", rates[key]["pct"],
                         available=x["availability"][key]["pct"], ms=time["ms_per_board"],
                         order="Random draws 1, 2 and 3" if key == "random" else None, extra=extras))
    keys = ("uncertainty-random", "uncertainty-serial26", "uncertainty-hybrid",
            "uncertainty-views", "uncertainty-alternating", "uncertainty-archive",
            "uncertainty-serial16", "hybrid-views", "hybrid-archive")
    comps = _pairs(x["contrasts"], keys, "Intervals resample puzzles within each of the two equally weighted groups.")
    comps[0]["detail"] = ("Switches pool three random draws per puzzle. The interval averages the three "
                          "differences before resampling each puzzle.")
    return _study("branch_controls", "sudoku", "Where to branch on Sudoku", n, "Supported",
                  ("uncertainty", "random"), rows, comps, sudoku=True,
                  question="Does the location of a temporary guess matter at fixed solver work?",
                  change=BRANCH + " Choose the intact board with the highest mean confidence over the original blanks.",
                  protocol="8,192 ordinary 26-clue boards and 8,192 high-search 24-clue boards, all generated and "
                           "checked for a unique solution. Timings use batches of 64 with sequential child calls.",
                  training=f"Job {d['job']} used the frozen released TRM at step 16,275. No solver or selector "
                           "was fitted to these puzzles.",
                  finding=f"Targeting uncertainty beat a random blank by {comps[0]['delta']:.3f} points "
                          f"and serial reasoning by {comps[1]['delta']:.3f}.",
                  analysis=f"Both planned comparisons passed. The two-view hybrid solved "
                           f"{rates['hybrid']['solved']-rates['uncertainty']['solved']} more puzzles net. "
                           "Its use of equivalent puzzle transformations makes it a stronger task-specific comparator.",
                  caveat=f"The serial baseline already solved {rates['serial26']['pct']:.3f}%. These generated puzzles "
                         "leave little headroom and the larger test against all competing policies failed.",
                  terms=["trm", "branch", "margin", "random", "serial", "views", "sudokuhybrid"],
                  links={"Generated cohort": "experiments/branch_controls/cohort.json", "Evaluation job": REPEAT})


def earlier(root: Path) -> list[dict]:
    """Build the seven earlier studies from recorded local results, in UTC date order."""
    root = Path(root)
    studies = [_history(root), _grid(root), _routing(root, False), _routing(root, True),
               _ablations(root), _sudoku(root), _transfer(root)]
    for study in studies:
        for path in study["sources"].values():
            _check((root / path).is_file(), f"missing source {path}")
    return studies
