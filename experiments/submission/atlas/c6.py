"""Job receipts for C6. The generated-Maze study is separate from the benchmark."""
from datetime import datetime
import hashlib
import json
import math

BASE = "experiments/cooperative/"
ROWS = 131072
ARMS = ("full", "private", "ungated")


def read(root):
    folder = root/BASE/"evidence"
    obj = json.loads((folder/"c6.json").read_text())
    for name in ("training", "dev", "confirm"):
        path = folder/("c6_"+name+".json")
        if path.exists():
            obj[name] = json.loads(path.read_text())
    return obj


def check_trace(entry, shared, windows):
    cfg = entry.get("config")
    audit = entry.get("audit")
    if audit:
        assert all(audit[k] for k in ("native", "private", "closed", "replay"))
        assert audit["projected"]>0 and audit["gated"]>0 and audit["donor_rms"]>0
        assert min(audit["terminal_grads"].values())>0
        assert ("gate" in audit["terminal_grads"]) == (entry["arm"]!="ungated")
    if cfg:
        assert cfg["code"]==entry["code"] and cfg["arm"] == entry["arm"]
        assert cfg["bank"]==entry["bank"].split(":") and cfg["seed"]==17
        assert cfg["gain"]==audit["gain"] and cfg["steps"]==3600 and cfg["batch"]==8
        common = {k:v for k,v in cfg.items() if k!="arm"}
        assert shared.setdefault("cfg",common)==common
    step=0
    for p in entry.get("trace") or []:
        assert cfg and p["step"] == step+p["updates"] <= 3600
        step=p["step"]
        assert all(math.isfinite(v) for v in p.values())
        assert p["misses"]==p["updates"]*6 and p["covered"]==p["updates"]*2
        assert p["rows"]==p["misses"]+p["covered"] and p["keep"]+p["need"]==p["misses"]
        assert 0<=p["gains"]<=p["need"] and 0<=p["losses"]<=p["keep"]
        assert p["recoveries"]==p["keep"]+p["gains"]-p["losses"]
        for key in ("need","keep","covered"):
            assert 0<=p[key+"_closed"]+p[key+"_open"]<=p[key]
            assert 0<=p[key+"_gate"]<=p[key]+1e-4
        key = (step,p["updates"])
        counts = [p[k] for k in ("release_hits","keep","need","covered","unique","max_reuse")]
        assert windows.setdefault(key,counts)==counts
    if entry.get("done"):
        assert step==entry["done"]["step"]==3600


def validate(data, root):
    files = set()
    def sha(name):
        files.add(BASE+name)
        return hashlib.sha256((root/BASE/name).read_bytes()).hexdigest()

    for k in ("evidence/c6.json","c6_snapshot.py","c6_fresh.py","c6_score.py","c6_stage.sh"):
        sha(k)
    stages = {}
    for tag,kind in (("m1","mine"), ("p1","check"), ("p2","replay"), ("t1","fit"), ("v1","eval")):
        path="evidence/"+tag+".sha256"
        stages[tag] = sha(path)
        mapped={"run.slurm":"c6_"+kind+".slurm",
                "submit.sh":"c6_submit"+("" if kind=="mine" else "_"+kind)+".sh"}
        if tag=="p2":
            mapped["submit.sh"]="c6_submit_check.sh"
        for row in (root/BASE/path).read_text().splitlines():
            h,f=row.split()
            if f.startswith(("C6_", "c6_")) or f in mapped:
                assert sha(mapped.get(f,f)) == h
            if f=="generate.cpp":
                source="experiments/maze_transfer/generate.cpp"
                files.add(source)
                assert hashlib.sha256((root/source).read_bytes()).hexdigest() == h
    datetime.strptime(data["checked"], "%Y-%m-%d %H:%M:%S")
    training=data.get("training")
    if training:
        train_sha=sha("evidence/c6_training.json")
        assert training["previous"]["layouts"]==394264 and training["d4_disjoint"]
        for split,n in (("dev",65536),("confirm",262144)):
            if data.get(split):
                info=data[split]
                sha("evidence/c6_"+split+".json")
                assert info["training_sha"]==train_sha and info["test"]["rows"]==n
                assert info["split"]==split and info["d4_disjoint"]
    ids, banks, shared, windows = set(), [], {}, {}
    for j in data["jobs"]:
        arm=j["arm"]
        assert j["id"].isdigit() and j["id"] not in ids
        ids.add(j["id"])
        assert j["code"]==stages[j["version"]] and 0<=j["seconds"]<=j["minutes"]*60+60
        assert j["minutes"]=={"m":360,"p":20,"t":360,"v":540}[j["version"][0]]
        done=j.get("done")
        if done:
            assert done["job"]==j["id"] and done["code"]==j["code"]
        if j["state"]=="COMPLETED":
            assert j["exit"]=="0:0" and (done or j.get("seal"))
        if arm.startswith("mine"):
            i=int(arm[-1])
            r=done or j.get("progress")
            if r:
                assert r["shard"]==i and r["rows"]==1024*r["blocks"]<=ROWS
                assert 0<=r["misses"]<=r["original_failed"]<=r["retried"]<=r["rows"]
                assert 0<=r["covered"]<=r["controls"]==r["rows"]//256
                if training:
                    t=training["tables"]["train-"+str(i)]
                    assert r["input_sha"]==t["encoded_sha256"] and r["manifest_sha"]==t["manifest_sha"]
                    assert t["rows"]==ROWS and t["excludes"]==394264+i*ROWS
            if done:
                assert done["rows"]==ROWS
            banks.append(j["id"])
        elif arm=="check" and j["version"]=="p2":
            if done:
                assert done["optimizer_steps"]==0 and done["trained"] is False
                assert done["checked_rows"]==32 and done["batch"]==16
                assert done["methods"]==["full","private","ungated","release","retry",
                                         "single","endpoint","first4","hide","all_adapted"]
                assert len(done["seconds"])==4 and all(v>0 for v in done["seconds"])
                assert done["mine"]==banks[0] and done["manifest_sha"]==data["jobs"][0]["progress"]["manifest_sha"]
        elif arm=="check":
            if done:
                checks=done["checks"]
                assert done["optimizer_steps"]==0 and set(checks)==set(ARMS)
                assert len({v["initial"] for v in checks.values()})==1
                assert all(v["checks"]["closed"] and v["finite_loss"] and v["backward"] for v in checks.values())
        elif arm in ARMS:
            assert training and j["bank"].split(":")==banks
            check_trace(j,shared,windows)
            if j.get("config"):
                assert j["config"]["training_sha"]==train_sha
        else:
            assert arm[:-1] in ("dev","confirm") and set(j["parents"].split(":"))<=ids
            assert data[arm[:-1]]["d4_disjoint"]
    return files
