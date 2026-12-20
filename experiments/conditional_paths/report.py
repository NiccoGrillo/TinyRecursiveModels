"""Reproduce the conditional comparison from recorded flags and costs only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .checks import validate, require
from .comparison import comparison, METHODS

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE/"evidence"
JOBS = {17: ("9666880","9666882"), 53: ("9666883","9666884")}
ATTEMPT = {17:7072217,53:7072253}
EXPECTED = {"gridless":{"winner","logit","take","changed","strength","energy","first",
                         "strict","shortest","exact"}}
SHAPES = {"first":(8192,0,8,16,0), "last":(8192,8192,8,16,0),
          "wide":(1024,0,32,4,100000),"smoke":(256,0,8,16,400000)}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    files = ("evaluate.py","paired_rollout.py","checks.py","SCORING.md","score.slurm")
    m = {key:sha(HERE/key) for key in files}
    m["metrics.py"] = sha(HERE.parent/"prefix_memory/metrics.py")
    m["io_utils.py"] = sha(HERE.parent/"prefix_memory/io_utils.py")
    m["backbone.py"] = sha(HERE.parent/"alternative_descent/backbone.py")
    m["validation.json"] = sha(EVIDENCE/"validation.json")
    for x in ("audit.py","branches.py","feedback.py","objective.py","proposal.py",
              "schedule.py","train.py","run.slurm","LOCK.md"):
        m[x] = sha(HERE/x)
    return m


def ledger(root, smoke):
    states = {}
    for line in (root/"scoring.psv").read_text().splitlines():
        job,state,exit_code,sec,*rest = line.split("|")
        states[job] = (state,exit_code,int(sec))
    seen = {}
    for line in (root/"scoring.txt").read_text().splitlines():
        job,tag,limit,part,which = line.split()
        if smoke != (part=="smoke"):
            continue
        if not (root/"jobs"/job/"predict.json").is_file() and states[job][0]!="COMPLETED":
            continue
        require(states[job][:2]==("COMPLETED","0:0"), "Slurm status")
        require(job.isdecimal() and int(limit)<=540, "job identity")
        for seed in JOBS if which=="both" else (int(which),):
            require((part,seed) not in seen,"duplicate partition")
            seen[part,seed] = (job,states[job][2])
    expected = {(p,s) for p in (("smoke",) if smoke else ("first","last","wide")) for s in JOBS}
    require(set(seen)==expected, f"missing or extra partitions {set(seen)^expected}")
    return seen,states


def one(root,job,part,seed,code):
    folder = root/"jobs"/job
    pred,env = read(folder/"predict.json"), read(folder/"environment.json")
    is_dev = part=="smoke"
    split = "dev" if is_dev else "test"
    require(pred["code"]==code and "GH200" in env["gpu"] and env["seed"]==76501,
            f"solver sources or environment {job}")
    require((pred["part"],pred["split"],pred["job"],pred["checkpoint"])==
            (part,split,job,10000 if is_dev else 20000),"job mismatch")
    require(pred["table_sha"]==read(root/"validation.json")[split]["sha256"],"wrong data")
    meta = pred["runs"][str(seed)]
    n,start,k,b,offset = SHAPES[part]
    fields = ("size","start","k","batch","root","seed")
    require(tuple(meta[f] for f in fields)==(n,start,k,b,ATTEMPT[seed]+offset,seed)
            and meta["checked_first"],"packing, parity or draw")
    names = list(METHODS[:3] if part=="wide" else METHODS)
    require(meta["names"]==names,"variant order")
    for info,arm,j in zip(meta["fits"],("peer","temporal"),JOBS[seed],strict=True):
        cfg = read(root/"jobs"/j/"config.json")
        require((info["fit"],info["arm"])==(j,arm) and (cfg["arm"],cfg["seed"])==(arm,seed)
                and cfg["scorer"]==pred["scorer"] and all(code[k]==v for k,v in cfg["code"].items()),
                "fit mismatch")
        if not is_dev:
            done = read(root/"jobs"/j/"done.json")
            require((info["schedule"],info["ema"],pred["checkpoint"])==
                    (done["schedule_sha"],done["ema_sha"],done["steps"]), "EMA lineage")
    require(meta["fits"][0]["schedule"]==meta["fits"][1]["schedule"],"unmatched noise or layout order")
    path = folder/f"outcomes_{seed}.npz"
    require(meta["outcomes_sha"]==sha(path),"outcome hash")
    with np.load(path,allow_pickle=False) as archive:
        require(set(archive.files)==EXPECTED["gridless"],"outcome keys")
        data = dict(archive)
    validate(data,k,len(names),n)
    return data,meta


def timing(panels):
    numbers = {}
    for seed in JOBS:
        meta = panels["wide",seed][1]
        for method in ("plain","never","peer","temporal"):
            for k in (2,4,8,16,32):
                key = f"{method}_{k}"
                t = meta["timing"][key]
                times = np.asarray(t["seconds"])
                require(t["batch"]==4 and times.shape==(6,) and (times>0).all() and
                        np.isfinite(times).all(), "standalone timing")
                entry = numbers.setdefault(key,dict(ms_per_layout=[],peak_bytes=[],batch=4,
                                                   native_descents=k*168))
                entry["ms_per_layout"].append(float(1000*times.mean()/4))
                entry["peak_bytes"].append(t["peak_bytes"])
    return numbers


def assemble(root=EVIDENCE,smoke=False):
    code = sources()
    jobs,states = ledger(root,smoke)
    panels = {key:one(root,job,*key,code) for key,(job,_) in jobs.items()}
    def stack(parts):
        def concat(field,s):
            return np.concatenate([panels[p,s][0][field] for p in parts],axis=2)
        return {key:np.stack([concat(key,s) for s in JOBS]) for key in sorted(EXPECTED["gridless"])}
    if smoke:
        return stack(["smoke"])
    data = comparison(stack(["first","last"]),stack(["wide"]))
    data["standalone"] = timing(panels)
    data["measurement"] = dict(standalone="GH200, ms per layout at batch four, six warm measurements per fit. Plain strips controller and extra reads. Never determines the matched ordinary accuracy.",
                               order=list(JOBS),evaluation_jobs={f"{k[0]}_{k[1]}":v[0] for k,v in jobs.items()},
                               evaluation_gpu_seconds=sum(t[2] for t in states.values()),
                               test_sha=read(root/"validation.json")["test"]["sha256"])
    return data


def development(data):
    h = data["strict"]
    picked = np.take_along_axis(h, data["winner"][...,None], -1)[...,0]
    info = {}
    for i,name in enumerate(METHODS):
        g = data["take"][:,i]
        info[name] = dict(taken_by_segment=g.sum((2,3)).tolist(),
                          layouts_with_any_edit=g.any((1,3)).sum(-1).tolist(),
                          layouts_with_changed_last_grid=data["changed"][:,i,-1].any(-1).sum(-1).tolist(),
                          correct_last=picked[:,i,-1].sum(-1).tolist(),
                          rescued=(picked[:,i,-1] & ~picked[:,0,-1]).sum(-1).tolist(),
                          displaced=(~picked[:,i,-1] & picked[:,0,-1]).sum(-1).tolist())
    return dict(note="Development, first 256, EMA 10,000, separate noise. Descriptive only.",
                seeds=list(JOBS),methods=info)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    args = p.parse_args()
    result = assemble(smoke=args.smoke)
    if args.smoke:
        result = development(result)
    args.out.write_text(json.dumps(result,sort_keys=True,allow_nan=False,indent=2)+"\n")
    print(json.dumps(result["methods"] if args.smoke else result["primary"]))
