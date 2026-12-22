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
    c4 = json.loads((folder/"c4.json").read_text()) if (folder/"c4.json").exists() else None
    replay = folder/"c4_replay.json"
    if c4 and replay.exists():
        c4["verification"] = json.loads(replay.read_text())
    c5 = json.loads((folder/"c5.json").read_text()) if (folder/"c5.json").exists() else None
    if c5:
        c5["fresh"] = json.loads((folder/"c5_fresh.json").read_text())["test"]
    return dict(**jobs,fresh=manifest["test"],c4=c4,c5=c5)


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
    if c.get("c4"):
        files.update({"evidence/c4.json","c4_stage.sh","c4_snapshot.py","C4_LOCK.md"})
        datetime.strptime(c["c4"]["checked"],"%Y-%m-%d %H:%M:%S")
        for job in c["c4"]["jobs"]:
            assert job["seed"]==17 and job["id"].isdigit() and job["id"] not in ids
            ids.add(job["id"])
            assert 0<=job["seconds"]<=14460 and job["minutes"]==240
            tag = job["version"]
            assert re.fullmatch("w[1-9][0-9]*",tag)
            path = "evidence/"+tag+".sha256"
            files.add(path)
            assert job["code"]==hashlib.sha256((root/BASE/path).read_bytes()).hexdigest()
            for f,sha in entries(tag).items():
                if f in c1 and f not in ("run.slurm","submit.sh","LOCK.md"):
                    assert sha==c1[f]
                    continue
                f = {"run.slurm":"c4.slurm","submit.sh":"c4_submit.sh","LOCK.md":"C4_LOCK.md"}.get(f,f)
                assert hashlib.sha256((root/BASE/f).read_bytes()).hexdigest()==sha
                files.add(f)
            if job["audit"]:
                check = job["audit"]
                assert all(check[k] for k in ("native","private","replay","stages"))
                assert check["donor_changed_positions"]>0 and min(check["terminal_grads"].values())>0
            if job["probe"]:
                assert job["probe"]["seed"]==17 and job["probe"]["layouts"]==128
            latest = 0
            for row in job["trace"] or []:
                assert row["step"]==latest+row["updates"]<=3200
                latest = row["step"]
                assert row["workers"]==row["updates"]*16
                assert 0<=row["changed"]<=row["allowed"]<=row["workers"]
                assert row["seconds"]<=job["seconds"]+120 and math.isfinite(row["loss"])
            if job["state"]=="COMPLETED":
                assert job["done"] and latest==3200
            if job["done"]:
                done = job["done"]
                assert done["job"]==job["id"] and done["code"]==job["code"] and done["seed"]==17
                assert done["cost"]["first_replay"] and done["cost"]["solver_steps"]==336
                for part,n in (("failed",280),("mixed",280),("natural",256)):
                    row = done["screen"][part]
                    assert row["replay"]["layouts"]==n
                    for name,method in row["methods"].items():
                        a = method["returned"]
                        assert 0<=a["hits"]<=method["available"]["hits"]<=a["n"]==2*n
                        assert sum(a["hits_by_draw"])==a["hits"]
                        assert sum(row["actions"][name])==4*n
                        if name!="router":
                            delta = row["contrasts"][name]["returned"]
                            assert delta["net"]==delta["gains"]-delta["losses"]
                            assert delta["net"]==row["methods"]["router"]["returned"]["hits"]-a["hits"]
        if c["c4"].get("verification"):
            files.update({"evidence/c4_replay.json","c4_verify.py","C4_RESULTS.md"})
            verification = c["c4"]["verification"]
            job = c["c4"]["jobs"][-1]
            assert verification["verified"] and verification["job"]==job["id"]
            assert job["state"]=="COMPLETED" and job["exit"]=="0:0"
            screen = job["done"]["screen"]
            assert set(screen)==set(verification["panels"])
            for part,checks in verification["panels"].items():
                row = screen[part]
                assert checks["layouts"]==row["layouts"]
                assert checks["panels_with_worker_gain"]==(
                    checks["already_covered_panels_with_worker_gain"]+checks["newly_covered_panels"])
                assert checks["newly_covered_panels"]==checks["available"]["could_rescue"]
                for arm in ("private","single","endpoint"):
                    path = checks["decomposition"][arm]
                    assert path["donor_slot_decisions"]==sum(row["actions"][arm][2:])
                    for metric in ("worker","available","returned"):
                        d = path[metric]
                        assert d["control"]==row["methods"][arm][metric]["hits"]
                        assert d["deployed"]==row["methods"]["router"][metric]["hits"]
                        for x,y,key in (("control","restored","restore_evidence"),
                                        ("restored","deployed","change_actions")):
                            assert d[y]-d[x]==d[key]["gains"]-d[key]["losses"]
                for i,m in enumerate(("returned","available")):
                    r = checks[m]
                    assert row["methods"]["off"][m]["hits"]==r["off_success"]
                    assert row["replay"]["oracle_success"][i]==r["hindsight_success"]
                    assert r["hindsight_success"]+r["no_joint_solution"]==row["layouts"]*2
                    assert r["off_success"]+r["could_rescue"]==r["hindsight_success"]
                    assert r["could_rescue"]+r["could_harm"]==sum(
                        row["replay"][key][i] for key in ("varied_layouts","varied_both"))
    if c.get("c5"):
        v=c["c5"]
        files.update({"evidence/c5.json","evidence/c5_fresh.json","C5_REVIEW.md","C5_LOCK.md",
                      "c5_fresh.py","c5_analysis.py","c5_score.py","c5_snapshot.py","c5_stage.sh"})
        datetime.strptime(v["checked"],"%Y-%m-%d %H:%M:%S")
        assert v["fresh"]["rows"]==v["fresh"]["multiple_shortest"]==65536
        assert v["fresh"]["excludes"]==328728
        assert hashlib.sha256((root/BASE/"evidence/c5_fresh.json").read_bytes()).hexdigest()==(
            "12302a49ef9967d68395d0477f4134de1a8060eed6b20b048c7ca7997c8d22ad")
        assert [(a["id"],a["seed"]) for a in v["c3"]]==[("9787148",17),("9793902",53)]
        for a in v["c3"]:
            assert a["minutes"]==540 and 0<=a.get("batches",0)<=2048
        common=None
        checked=set()
        for job in v["jobs"]:
            tag,arm=job["version"],job["arm"]
            assert re.fullmatch("[hfj][1-9][0-9]*",tag)
            assert job["id"] not in ids and job["id"].isdigit()
            ids.add(job["id"])
            assert 0<=job["seconds"]<=job["minutes"]*60+60
            assert job["minutes"]=={"h":60,"f":360,"j":540}[tag[0]]
            path="evidence/"+tag+".sha256"
            files.add(path)
            assert job["code"]==hashlib.sha256((root/BASE/path).read_bytes()).hexdigest()
            if tag in ("h1","f1"):
                assert job["seconds"]==0 and job["state"]=="CANCELLED"
                continue
            checked.add(tag)
            if arm.startswith("eval"):
                if job["state"]=="COMPLETED":
                    assert re.fullmatch("[a-f0-9]{64}",job["seal"])
                continue
            d=job["done"]
            if job["state"]=="COMPLETED":
                assert d and d["job"]==job["id"] and d["code"]==job["code"] and d["seed"]==17
            if arm=="bank":
                if d:
                    assert d["layouts"]==4591 and d["groups"]==[1519,1536,1536]
                    assert sum(d["misses"])==d["distinct_misses"]+d["both"]<=3038
                continue
            assert arm in ("full","private","standard")
            cfg=job["config"]
            if cfg:
                assert cfg["arm"]==arm and cfg["code"]==job["code"] and cfg["bank"]==job["bank"]
                assert cfg["steps"]==3600 and cfg["batch"]==8 and cfg["seed"]==17
                key=[cfg[k] for k in ("gain","initial","parameters","bank_sha")]
                if common is None:
                    common=key
                assert common==key
            audit=job["audit"]
            if audit:
                assert audit["native"] and audit["private"] and audit["replay"]
                assert audit["donor_rms"]>0 and min(audit["terminal_grads"].values())>0
            step=0
            for row in job["trace"] or []:
                assert row["step"]==step+row["updates"]<=3600
                step=row["step"]
                assert row["rows"]==8*row["updates"]
                assert 0<=row["recoveries"]<=row["misses"]<=row["rows"]
                assert 0<=row["gains"]<=row["recoveries"]
                assert 0<=row["losses"]<=row["misses"]-row["recoveries"]
                assert all(math.isfinite(row[k]) for k in ("loss","nll","grad","shift"))
            if d:
                assert d["step"]==step==3600 and d["arm"]==arm
        common_windows={}
        for job in v["jobs"]:
            if not job.get("trace") or job["prior"]!="none":
                continue
            for record in job["trace"]:
                # Training objectives differ, the frozen team and untouched reference must match.
                exposure=tuple(record[k] for k in ("updates","rows","misses","both_miss","release_hits",
                                                    "unique","max_reuse"))
                key=(record["step"],record["updates"])
                assert exposure==common_windows.setdefault(key,exposure)
        for tag in checked|{"j2"}:
            files.add("evidence/"+tag+".sha256")
            renames={"LOCK.md":"C5_LOCK.md","run.slurm":"c5_eval.slurm" if tag.startswith("j") else "c5.slurm",
                     "submit.sh":{"h":"c5_submit.sh","f":"c5_submit_fit.sh","j":"c5_submit_eval.sh"}[tag[0]]}
            for f,sha in entries(tag).items():
                if f in entries("w1") and f not in renames:
                    assert sha==entries("w1")[f]
                    continue
                src=renames.get(f,f)
                assert hashlib.sha256((root/BASE/src).read_bytes()).hexdigest()==sha
                files.add(src)
    return {BASE+p for p in files}
