"""Load the generated-data C3 ledger separately from benchmark and historical rows."""
from datetime import datetime
import hashlib
import json
import math
import re


BASE = "experiments/cooperative/"


def read_c3(root):
    folder = root/BASE/"evidence"
    manifest = json.loads((folder/"fresh.json").read_text())
    path = folder/"jobs.json"
    jobs = json.loads(path.read_text()) if path.exists() else dict(checked=None,jobs=[])
    return dict(**jobs,fresh=manifest["test"])


def validate_c3(c,root):
    test = c["fresh"]
    assert test["rows"]==test["multiple_shortest"]==32768 and test["excludes"]==295960
    assert test["sha256"]=="7a0a6e90924ee3c041fa45512c65b364b6ca23df0175756c5289d5145c2597c1"
    files = {"LOCK.md","REVIEW.md","snapshot.py","evidence/fresh.json","controller.py","credit.py",
             "c3train.py","rollout.py","evaluate.py","fresh.py","submit.sh","run.slurm","stage.sh",
             "evidence/c1.sha256","evidence/e1.sha256","eval.slurm","eval.sh","score.py","README.md"}
    files.update({"C4.md","ARCHITECT.md","CRITIC.md","flow.py","utility.py","joint_credit.py"})
    if c["checked"]:
        files.add("evidence/jobs.json")
        datetime.strptime(c["checked"], "%Y-%m-%d %H:%M:%S")
    ids = set()
    for j in c["jobs"]:
        assert j["id"].isdigit() and j["id"] not in ids and j["minutes"]==540
        ids.add(j["id"])
        assert j["arm"] in ("linked","single","private") and re.fullmatch("c[1-9][0-9]*",j["version"])
        assert j["first"] in (17,53)
        files.add("evidence/"+j["version"]+".sha256")
        assert [f["seed"] for f in j["fits"]]==([17,53] if j["first"]==17 else [53])
        for f in j["fits"]:
            prev = 0
            for p in f["points"]:
                assert f["ready"] and prev<p["step"]<=6000 and math.isfinite(p["loss"])
                assert p["counts"]["layouts"]==p["updates"]*4 and p["unique"]<=4*p["step"]
                assert all(0<=v<=p["counts"]["layouts"]*4 for v in p["counts"].values())
                prev = p["step"]
            assert prev==f["steps"]
            if f["final"]:
                assert prev==6000 and re.fullmatch("[a-f0-9]{64}",f["final"])
            if j["state"]=="COMPLETED":
                assert f["final"]
    for entry in (root/BASE/"evidence/c1.sha256").read_text().splitlines():
        sha,file = entry.split()
        if file in files:
            assert hashlib.sha256((root/BASE/file).read_bytes()).hexdigest()==sha
    def entries(tag):
        return {file:h for h,file in (line.split() for line in
                (root/BASE/"evidence"/(tag+".sha256")).read_text().splitlines())}
    c1,e1 = entries("c1"),entries("e1")
    assert set(e1)=={f for f in c1 if f.endswith(".py")}|{"evaluate.py","eval.sh","eval.slurm"}
    for file,h in e1.items():
        if file in c1:
            assert c1[file]==h
        else:
            assert hashlib.sha256((root/BASE/file).read_bytes()).hexdigest()==h
    return {BASE+p for p in files}
