"""Cross-check Isambard lineage, matched reader fits and evaluation identifiers."""
from pathlib import Path
import math
import json

import numpy as np

from ..conditional_paths import report as trials
from ..conditional_paths.checks import require
from ..conditional_paths.report import sha, read
from .choices import READERS, PARTS, NAMES, SEEDS

HERE = Path(__file__).resolve().parent
ROOT = HERE/"evidence"
JOBS = ROOT/"jobs"
VALID = trials.EVIDENCE/"validation.json"


def sources(stage):
    upstream = trials.sources()
    paths = ["LOCK.md","run.slurm","collect.py"]
    if stage!="collect":
        paths.extend(("READERS.md","reader.py","fit.py"))
    if stage=="score":
        paths.extend(("choices.py","evaluate.py","score.slurm","budget.py"))
    files = ("io_utils.py","metrics.py","backbone.py","branches.py","feedback.py","proposal.py","validation.json")
    return dict({name:sha(HERE/name) for name in paths},**{name:upstream[name] for name in files})


def allocation(scoring=False):
    data = {}
    records = "scoring" if scoring else "allocation"
    for line in (ROOT/(records+".psv")).read_text().splitlines():
        j,state,exit_code,sec,submit,beg,finish,limit,res = line.split("|")
        require(j.isdecimal() and j not in data and int(limit)<=540,"invalid allocation")
        data[j] = dict(state=state,exit_code=exit_code,seconds=int(sec),limit=int(limit),resources=res)
    path = ROOT/("scoring.txt" if scoring else "jobs.txt")
    used = {}
    for line in path.read_text().splitlines():
        j,tag,limit,*spec = line.split()
        record = data[j]
        require(int(limit)==record["limit"] and record["seconds"]<=int(limit)*60+60,"resource limit")
        if record["state"]!="COMPLETED":
            require(record["state"] in ("CANCELLED","FAILED","TIMEOUT","OUT_OF_MEMORY","NODE_FAIL"),
                    "unfinished jobs")
            continue
        require("gres/gpu=1" in record["resources"].split(",") and record["exit_code"]=="0:0","job failure")
        key = "score" if scoring else "collect" if spec==["collect"] else spec[2]
        require(key not in used,"duplicate successful submission")
        used[key] = (j,spec,record["seconds"])
    return used,sum(z["seconds"] for z in data.values())


def gpu(path,seed):
    env = read(path/"environment.json")
    require("GH200" in env["gpu"] and env["seed"]==seed,"invalid GPU or seed")


def collection(job):
    folder = JOBS/job
    gpu(folder,77137)
    data = read(folder/"summary.json")
    require(data["code"]==sources("collect") and data["times"]==[42,84,168]
            and data["scorer"]==read(trials.EVIDENCE/"jobs"/"9666880"/"config.json")["scorer"],
            "collector lineage")
    info = {}
    for i,seed in enumerate(SEEDS):
        summary = {}
        for split,n in (("train",8192),("dev",256)):
            row, = [v for v in data["rows"] if (v["seed"],v["split"])==(seed,split)]
            require(row["data"]==read(VALID)[split]["sha256"] and row["n"]==n
                    and row["first"]==i*n+256*(split=="dev") and row["layouts_per_call"]==16
                    and row["root"]==8100000+seed*10000+60000*(split=="dev")
                    and len(bytes.fromhex(row["sha"]))==32,"collected partition")
            require(max(row["terminal"],row["archive"])<=row["any"]<=n and
                    0<row["mixed"]<=row["any"] and row["seconds"]>0,"invalid collection")
            summary[split] = {k:row[k] for k in ("terminal","archive","any","mixed","n","seconds")}
            if split=="dev":
                for method in ("terminal","archive"):
                    seq = np.array([v[method] for v in row["clock"]])
                    require(seq.shape==(12,) and (seq>0).all() and np.isfinite(seq).all(),"clock")
                    summary[method+"_ms"] = float(seq.mean()*1000/16)
        info[str(seed)] = summary
    return dict(job=job,sha=sha(folder/"summary.json"),stats=info)


def training():
    jobs,cost = allocation()
    require(set(jobs)=={"collect","17","53"},"incomplete bank training")
    bank = collection(jobs["collect"][0])
    fits = {}
    sizes = set()
    for seed in SEEDS:
        job,spec,_ = jobs[str(seed)]
        require(spec==["fit","joint",str(seed),bank["job"]],"reader request")
        folder = JOBS/job
        gpu(folder,seed)
        cfg,done,audit = (read(folder/(f+".json")) for f in ("config","done","audit"))
        require(done["config"]==cfg==dict(arms=list(READERS),seed=seed,code=sources("fit"),
                steps=3200,lr=.001,warm=150,ema=.99,bank=bank["job"],archive_sha=bank["sha"]),
                "reader fit provenance")
        require(len({x["schedule"] for x in done["fits"]})==1,"training order not matched")
        history = [json.loads(v) for v in (folder/"train.jsonl").read_text().splitlines()]
        steps = [1,20,*range(100,3201,100)]
        require([v["arm"] for v in history]==[a for a in READERS for _ in steps],"incomplete fit")
        summary = {}
        for arm,fit in zip(READERS,done["fits"],strict=True):
            test = audit[arm]
            sizes.add(test["parameters"])
            require(test["identity"] and all(z>0 and math.isfinite(z) for z in test["grad"].values())
                    and (test["delta"]>0 if arm=="joint" else test["delta"]<1e-4),"reader preflight")
            logs = [x for x in history if x["arm"]==arm]
            require([v["step"] for v in logs]==steps and fit["arm"]==arm and fit["seed"]==seed
                    and fit["steps"]==3200 and len(bytes.fromhex(fit["ema_sha"]))==32
                    and len(bytes.fromhex(fit["schedule"]))==32,"EMA configuration")
            require(fit["checks"]==[[v["step"],v["dev"]] for v in logs if "dev" in v] and
                    [s for s,_ in fit["checks"]]==[200,800,1600,2400,3200],"reader dev schedule")
            last = 0
            for v in logs:
                loss,binary,order,mass,norm = v["mean"]
                require(np.isfinite(v["mean"]).all() and norm>0 and v["updates"]==v["step"]-last
                        and np.isclose(loss,binary+.6*order+.35*mass,atol=1.e-6),"training record")
                last = v["step"]
            dev = logs[-1]["dev"]
            require(dev["n"]==512 and dev["selected"]-dev["energy"]==dev["gains"]-dev["losses"]
                    and dev["selected"]<=dev["available"],"development partition")
            summary[arm] = dict(ema=fit["ema_sha"],seconds=fit["seconds"],peak=fit["peak_bytes"],
                                dev=dev,loss=logs[-1]["mean"][0])
        fits[str(seed)] = dict(job=job,hash=sha(folder/"done.json"),models=summary)
    require(len(sizes)==1,"capacity mismatch")
    return dict(collection=bank,readers=fits,parameters=sizes.pop(),gpu_seconds=cost,
                collection_seconds=jobs["collect"][2])


def load_choices(training_records):
    jobs,cost = allocation(scoring=True)
    job,spec,_ = jobs["score"]
    folder = JOBS/job
    gpu(folder,697661)
    meta = read(folder/"score.json")
    require(meta["code"]==sources("score") and meta["order"]==list(NAMES) and
            meta["job"]==job and meta["choices_sha"]==sha(folder/"groups.npz")
            and meta["table"]==read(VALID)["test"]["sha256"],"scoring identity")
    trials_by_part,_ = trials.ledger(trials.EVIDENCE,False)
    require(spec==[training_records["readers"][str(seed)]["job"] for seed in SEEDS]+[
        trials_by_part[part,seed][0] for seed in SEEDS for part in PARTS]+[trials_by_part["wide",17][0]],"source partitions")
    records,panels = {},{}
    for seed in SEEDS:
        fit = training_records["readers"][str(seed)]
        src = meta["runs"][str(seed)]
        require((src["fit"],src["done_sha"])==(fit["job"],fit["hash"]),"wrong trained reader")
        timing = {}
        for arm in READERS:
            require(src["models"][arm]["ema"]==fit["models"][arm]["ema"],"test EMA")
            stats = src["timing"][arm]
            seq = np.array(stats["seconds"])
            require(stats["batch"]==16 and seq.shape==(24,) and (seq>0).all() and np.isfinite(seq).all(),
                    "bad reader timings")
            timing[arm] = dict(ms=float(seq.mean()*1000/16),extra_peak=stats["extra_peak"])
        records[str(seed)] = timing
        for part in (*PARTS,"wide"):
            source = src["parts"][part]
            j = trials_by_part[part,seed][0]
            a,record = trials.one(trials.EVIDENCE,j,part,seed,trials.sources())
            require((source["job"],source["source_sha"],source["grids"],source["energy_file"])==
                (j,sha(trials.EVIDENCE/"jobs"/j/"predict.json"),record["private_sha"],record["outcomes_sha"]),
                "candidate or energy provenance")
            panels[seed,part] = a
    with np.load(folder/"groups.npz",allow_pickle=False) as data:
        picks = np.stack([data[f"seed_{s}"] for s in SEEDS])
    require(picks.shape==(2,len(NAMES),16384) and picks.dtype==np.uint8 and picks.max()<24,
            "reader choices")
    return dict(zip(NAMES,picks.transpose(1,0,2),strict=True)),panels,dict(job=job,gpu_seconds=cost,timing=records)
