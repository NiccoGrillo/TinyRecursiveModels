"""Join predeclared schedules with complete official-split evidence only."""
from pathlib import Path
import math
import json

from experiments.official_eval.historical import historical, TEST

FOLDER = "experiments/official_eval/"
SDK = "a2fd52aea23d331d5b4ee723c856236e838a9fb9a70e66f4e0e0cf26c338c6a8"
TASKS = {
    "maze": ("Solver and reader", "Maze-Hard", "release_five", 1000, 16, "maze_protocol.md",
             "The default reference uses the public EBR weights with five attempts of 336 steps. It returns the final grid with the lowest energy. "
             "The paper averages over three training seeds. We run one public checkpoint with two random streams and a smaller batch. "
             "Continued solvers received 12,000 additional training updates on a pool of 32,768 generated mazes. "
             "A learned reader adds correctness labels from 16,384 other mazes. Each run returns one grid per maze. Only the two four-plus-four policies use two solvers in one run."),
    "editor": ("Revising an answer", "Maze-Hard", "width8", 1000, 16, "editor.py",
               "The baseline uses EBR after 12,000 additional training updates, eight attempts of 42 steps and a reader trained for 9,600 updates without the solver’s energy score. The editor adds four drafts and keeps all originals. "
               "Both short and long editors start from random weights. Only the editor changes. Compare these methods within this group because the way random starts are generated can differ across experiments."),
    "sudoku": ("Serial and branching inference", "Sudoku-Extreme", "serial16", 422786, 64, "sudoku.py",
               "All methods start with the same frozen third-party TRM-MLP from gaoxin492 at update 16,275. We check that 16 rounds reproduce its native evaluation on a development batch. "
               "The 26-round serial run isolates the effect of spending more computation. The other three methods spend the same 26 total rounds in different ways. "
               "We choose by confidence without checking Sudoku rules. The two methods using equivalent views do use Sudoku symmetries."),
    "history": ("Earlier full-test runs", "Maze-Hard", "history_released", 1000, 20, "historical.py",
                "These retrospective runs use the original 1,000 training mazes. The continued versions received 8,000 more updates on the same mazes. "
                "The reference runs the public EBR five times and takes the answer with lowest energy. Unlike the new reader studies, these runs used no extra generated training layouts. "
                "Their batch size and random draws differ from the new evaluations. Only exact match is reported here."),
}
SDK_RULES = {
    "serial16": "Run the native 16 rounds on the input. Return the final board.",
    "serial26": "Continue a single trajectory to 26 rounds. Return the final board.",
    "uncertainty": "Run 14 rounds. At rounds 6, 10 and 14, find the blank with the smallest probability gap between its top two digits. Try each digit in its own copy for one round, then restore the original clues for a second round. Choose among nine boards by mean confidence on the original blanks. Total work is 14 + 3 × 2 × 2.",
    "views": "Use the input and a Sudoku-preserving transformation. Run each for 13 rounds, retaining all 26 boards. Invert the transformation and choose by mean confidence.",
    "hybrid": "Use two equivalent views. On each, run nine rounds and create two branches at the most uncertain blank. Try a different leading digit in each for one round and restore the original clues for another. Choose among six boards by mean confidence. Total work is 2 × (9 + 2 × 2).",
}


def read(path):
    return json.loads(path.read_text())


def results(root):
    root = Path(root)
    folder = root / FOLDER / "evidence"
    manifest = read(folder / "jobs.json")
    plans = read(folder / "design.json")
    groups = []
    for key, (title, dataset, reference, n, batch, protocol, intro) in TASKS.items():
        path = folder / (key + ".json")
        if key not in plans and key != "history":
            continue
        jobs = [r for r in manifest["jobs"] if r["group"] == key]
        pairs = []
        if key == "history":
            rows = historical(root)
            source = rows[0]["source"]
        elif path.exists():
            if not jobs or any(j["state"]!="COMPLETED" for j in jobs):
                raise ValueError(f"{key} must have completed jobs")
            data = read(path)
            is_sdk = key == "sudoku"
            job_ids = data["jobs"] if is_sdk else [data["job"]]
            assert set(map(str, job_ids)) == {j["id"] for j in jobs}
            assert data["n"] == n and data["batch"] == batch
            assert data["test_sha256" if is_sdk else "table"] == (SDK if is_sdk else TEST)
            source = str(path.relative_to(root))
            rows = data["rows"]
            assert len(rows) == len(plans[key])
            for row, plan in zip(rows, plans[key]):
                assert all(row[k] == plan[k] for k in ("id", "depth", "total_steps")), row["id"]
                if is_sdk:
                    row["total"] = n
                else:
                    row["count"] = row["counts"]["exact"]
                    assert row["total"] == 2*n
                assert math.isclose(row["ms"], 1000*row["seconds"]/n, abs_tol=.00001)
            pairs = data.get("pairs", data.get("comparisons", [])) + data.get("extra_pairs", [])
        else:
            rows = plans[key]
            source = FOLDER+"evidence/design.json"
        if key == "sudoku":
            for row in rows:
                row.update(training="Frozen third-party TRM-MLP at training step 16,275. No additional fitting.", rule=SDK_RULES[row["id"]])
        groups.append(dict(id=key, title=title, dataset=dataset, reference=reference, n=n, batch=batch,
                           protocol=FOLDER+protocol, intro=intro, rows=rows, source=source, jobs=jobs, pairs=pairs))
    return dict(groups=groups, **manifest)


def validate_groups(board):
    paths = {FOLDER+"evidence/jobs.json", FOLDER+"evidence/design.json"}
    for group in board["groups"]:
        paths.update([group["source"], group["protocol"]])
        rows = {r["id"]: r for r in group["rows"]}
        assert group["reference"] in rows and len(rows)==len(group["rows"])
        measured = group["rows"][0].get("exact") is not None
        for row in rows.values():
            assert row["training"] and row["rule"] and row["name"]
            assert 0 < row["depth"] <= row["total_steps"]
            assert (row.get("exact") is not None) == measured
            assert (row.get("ms") is not None) == measured
            if measured:
                assert row["ms"] > 0 and math.isfinite(row["ms"])
                assert row["total"] % group["n"] == 0
                for metric, count in row.get("counts", {"exact": row["count"]}).items():
                    assert 0 <= count <= row["total"]
                    assert math.isclose(row[metric], 100*count/row["total"], abs_tol=1e-7)
        for pair in group["pairs"]:
            metric = pair.get("metric", "exact")
            a, b = rows[pair["a"]], rows[pair["b"]]
            diff = a[metric] - b[metric]
            assert math.isclose(diff, pair.get("delta_pp", pair.get("delta")), abs_tol=1e-7)
    return paths
