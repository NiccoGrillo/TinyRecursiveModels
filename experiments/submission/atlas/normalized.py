"""Read the solver ledger separately from earlier campaigns. No training data required."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import math
import re

BASE = "experiments/normalized/"


def read_normalized(root):
    path = root / BASE
    restore = path/"evidence/restore.json"
    return dict(**json.loads((path/"evidence/jobs.json").read_text()),
                restore=json.loads(restore.read_text()) if restore.is_file() else [],
                ties=json.loads((path/"evidence/ties.json").read_text()),
                transitions=json.loads((path/"evidence/transitions.json").read_text()))


def validate_transitions(t):
    assert t["order"]==["strict_failure","other_strict_path","reference"]
    for key,n,repeats in [("public",1000,2),("fresh",3072,2),("transfer",8192,4)]:
        cohort = t[key]
        assert cohort["layouts"] == n and len(cohort["seeds"]) == repeats
        for p in cohort["pairs"]:
            m = p["matrix"]
            assert p["total"] == n*repeats and len(p["by_fit"]) == repeats
            for fit in p["by_fit"]:
                assert sum(map(sum,fit)) == n and all(x>=0 for row in fit for x in row)
            assert m == [[sum(fit[i][j] for fit in p["by_fit"]) for j in range(3)] for i in range(3)]
            before,after = (cohort["scores"][p[which]] for which in ("baseline","tested"))
            assert sum(m[2]) == before["exact"] and sum(v[2] for v in m) == after["exact"]
            assert p["net_exact_from_failures"] == m[0][2]-m[2][0]
            assert p["net_exact_from_ties"] == m[1][2]-m[2][1]
            assert p["strict_gain"] == sum(m[0][1:]) and p["strict_loss"] == m[1][0]+m[2][0]
            assert after["strict"]-before["strict"] == p["strict_gain"]-p["strict_loss"]
        for metric,values in cohort.get("reader",{}).items():
            assert values["available"] + values["absent"] == n*repeats
            assert values["returned"] + values["overlooked"] == values["available"]
            assert values["returned"] == cohort["scores"][cohort["pairs"][0]["tested"]][metric]


def validate_normalized(d, root):
    datetime.strptime(d["checked"], "%Y-%m-%d %H:%M:%S")
    assert d["columns"] == ["step", "fit_seconds", "loss", "peak_bytes"]
    assert {j["seed"] for j in d["jobs"]} == {17, 53, 107}
    assert d["ties"]["distinct_wall_masks_up_to_rotation_and_reflection"] == 2000
    for part in ("train", "test"):
        assert d["ties"][part] == dict(rows=1000, unique_shortest=0, multiple_shortest=1000,
                                       canonical_matches=1000)
    validate_transitions(d["transitions"])
    files = {"transitions.py", "evidence/transitions.json", "evidence/jobs.json", "evidence/ties.json", "LOCK.md", "CRITIQUE.md",
             "REVISION.md", "revision.py", "test_revision.py", "solver.py", "test_solver.py",
             "benchmark.py", "contrast.py", "follow.py", "follow.slurm", "after.sh",
             "snapshot.py", "tie_audit.py", "submit.sh", "train.slurm"}
    seen = {}
    for j in d["jobs"]:
        assert j["id"].isdigit() and j["id"] not in seen and re.fullmatch("s[0-9]+", j["version"])
        assert j["minutes"] == 540 and j["seconds"] >= 0
        assert j["prior"] is None or seen[j["prior"]]["seed"] == j["seed"]
        assert j["steps"] == (j["points"][-1][0] if j["points"] else 0)
        prev = elapsed = 0
        for step, sec, loss, mem in j["points"]:
            assert prev < step <= 50000 and elapsed <= sec <= j["seconds"] + 120
            assert mem > 0 and math.isfinite(loss)
            prev, elapsed = step, sec
        if j["final"] is not None:
            assert j["steps"] == 50000 and 50000 in j["saved"] and re.fullmatch("[a-f0-9]{64}", j["final"])
        seen[j["id"]] = j
        files.add("evidence/"+j["version"]+".sha256")
    for follow in d.get("downstream", []):
        assert follow["id"].isdigit() and follow["id"] not in seen and follow["minutes"] == 300
        assert re.fullmatch("f[0-9]+",follow["version"]) and follow["mode"] in ("reader","evaluate")
        assert [seen[parent]["seed"] for parent in follow["parents"]] == [17,53,107]
        files.add(f"evidence/{follow['version']}_{follow['mode']}.sha256")
    if d["restore"]:
        files.add("evidence/restore.json")
        assert sorted(row["seed"] for row in d["restore"]) == [17,53,107]
        for row in d["restore"]:
            job = seen[row["job"]]
            assert row["seed"]==job["seed"] and row["step"]==5000 and row["step"] in job["saved"]
            assert row["ema_tensors"]==15 and row["updates_performed"]==0 and row["bytes"]>0
            assert re.fullmatch("[a-f0-9]{64}",row["sha256"])
    files.update({"SELECTION.md","selection.py","README.md","check_resume.py","paired.py"})
    # Both pre-run documents and submitted code must stay reproducible.
    extras = dict(zip(("backbone.py","adaptive.py","budget.py","reader.py"),
                      ("alternative_descent","live_budget","answer_archive","answer_archive")))
    paths = {BASE+p for p in files}
    for path in sorted(paths):
        if not path.endswith(".sha256"):
            continue
        for entry in (root/path).read_text().splitlines():
            sha, name = entry.split()
            if name == "inputs.txt":
                assert sha == "f92cc2c241b7b9c03d1fce40b40761ece5de22ed86409bdb8252cc2d3c1d0b3b"
                continue
            assert name in files or name in extras
            file = "experiments/"+extras[name]+"/"+name if name in extras else BASE+name
            assert hashlib.sha256((root/file).read_bytes()).hexdigest() == sha
            paths.add(file)
    return paths
