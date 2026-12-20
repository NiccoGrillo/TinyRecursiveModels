"""Audit, join and replay new layouts. No private grids or held-out labels required."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..answer_archive import audit_records as archive
from ..conditional_paths.checks import require
from ..conditional_paths.report import sha, read
from ..prefix_memory.metrics import paired
from .history import READERS, FIT_SEEDS, BASE_SEEDS, STEPS

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE/"evidence"
JOBS = EVIDENCE/"jobs"


def code(training=False):
    result = archive.sources("fit")
    result["budget.py"] = sha(HERE.parent/"answer_archive/budget.py")
    result["fresh.json"] = sha(EVIDENCE/"fresh.json")
    for p in ("PLAN.md","long.slurm","history.py","longfit.py","longscore.py"):
        result[p] = sha(HERE/p)
    if training:
        for name in ("budget.py","longscore.py"):
            result[name] = sha(EVIDENCE/"history1"/(name+".txt"))
    return result


def accounting(scoring):
    stem = "scoring" if scoring else "allocation"
    ledger = EVIDENCE/("scoring.txt" if scoring else "jobs.txt")
    lines = (EVIDENCE/(stem+".psv")).read_text().splitlines()
    records = {row.split("|")[0]:row.split("|") for row in lines}
    jobs,cost = {},0
    for line in ledger.read_text().splitlines():
        job,tag,limit,*spec = line.split()
        j,state,exit_code,sec,start,_,end,minutes,res = records.pop(job)
        cost += int(sec)
        require(int(limit)==int(minutes)==150 and "gres/gpu=1" in res.split(","),"resource request")
        if state in ("FAILED","NODE_FAIL","OUT_OF_MEMORY","TIMEOUT"):
            continue
        require(state=="COMPLETED" and exit_code=="0:0" and j.isdecimal(),"job incomplete")
        require(spec[0]==("score" if scoring else "train") and tuple(spec) not in jobs,"duplicate job")
        jobs[tuple(spec)] = j
    require(not records,"unaccounted job")
    return jobs,cost


def training():
    jobs,cost = accounting(False)
    require(set(jobs)=={("train",)},"training identity")
    job = jobs["train",]
    path = JOBS/job
    archive.gpu(path,92451)
    config,done,audit = [read(path/f"{name}.json") for name in ("config","done","audit")]
    bank = archive.collection("9673365")
    require(config==done["config"]==dict(bank=bank["job"],bank_sha=bank["sha"],seeds=list(FIT_SEEDS),
        arms=list(READERS),steps=STEPS,lr=.001,warm=150,ema=.99,code=code(training=True)),"training config")
    history = [json.loads(v) for v in (path/"train.jsonl").read_text().splitlines()]
    steps = [1,20,*range(200,STEPS+1,200)]
    expected = [(s,r) for s in FIT_SEEDS for r in READERS]
    require([(r["seed"],r["arm"],r["step"]) for r in history]==
            [(s,r,t) for s,r in expected for t in steps],"incomplete log")
    checks,identities = {},{}
    for (s,r),summary in zip(expected,done["fits"],strict=True):
        group = [v for v in history if v["seed"]==s and v["arm"]==r]
        pre = audit[str(s)][r]
        require(pre["parameters"]==44260 and min(pre["gradients"])>0 and
                np.isfinite(pre["gradients"]).all() and (r=="joint" or pre["delta"]<1.e-4),"preflight")
        require((summary["seed"],summary["arm"],summary["steps"])==(s,r,STEPS) and
                len(bytes.fromhex(summary["ema_sha"]))==32,"EMA receipt")
        identity = (summary["initialization"],summary["schedule"])
        require(identities.setdefault(s,identity)==identity and all(len(bytes.fromhex(a))==32 for a in identity),
                "schedule or initialization")
        prev = 0
        for row in group:
            loss,binary,order,mass,norm = row["mean"]
            require(row["updates"]==row["step"]-prev and np.isfinite(row["mean"]).all() and norm>0
                    and np.isclose(loss,binary+.6*order+.35*mass,atol=1.e-6),"loss or step")
            prev = row["step"]
        require([[row["step"],row["dev"]] for row in group if "dev" in row]==summary["checks"],
                "development logs")
        checkpoints = {str(t):dev for t,dev in summary["checks"] if t%3200==0}
        require(set(checkpoints)=={"3200","6400","9600"} and
                all(x["n"]==512 and x["available"]==507 and x["energy"]==501 and
                    x["selected"]-501==x["gains"]-x["losses"] for x in checkpoints.values()),
                "fixed development panels")
        checks.setdefault(str(s),{})[r] = dict(ema_sha=summary["ema_sha"],peak_bytes=summary["peak_bytes"],
            seconds=summary["seconds"],last_loss=group[-1]["mean"][0],dev=checkpoints)
    return dict(job=job,sha=sha(path/"done.json"),gpu_seconds=cost,models=checks)


def shard(job,s,part,train):
    root = JOBS/job
    archive.gpu(root,93152)
    v = read(root/"score.json")
    require((v["seed"],v["part"],v["job"],v["root"],v["offset"],v["n"],v["batch"])==
          (s,part,job,9510000+s,8192*(part=="last"),8192,16),"evaluation cohort")
    require(v["table"]==read(EVIDENCE/"fresh.json")["test"]["sha256"]
            and v["code"]==code() and v["scorer"]==read(archive.JOBS/"9673365"/"summary.json")["scorer"]
            and (v["fit"],v["fit_sha"])==(train["job"],train["sha"])
            and v["readers"]==list(READERS) and v["fits"]==list(FIT_SEEDS),"provenance")
    require(v["groups_sha"]==sha(root/"groups.npz") and
            all(len(bytes.fromhex(v[k]))==32 for k in ("selections_sha","grids_sha")),"receipt")
    with np.load(root/"groups.npz",allow_pickle=False) as pack:
        a = dict(pack)
    shapes = dict(e=(24,),short=(4,),full=(20,),keep=(24,),ordering=(20,2),
                  strict=(24,),shortest=(24,),exact=(24,))
    require(set(a)==set(shapes) and all(a[k].shape==(8192,*shape) for k,shape in shapes.items()),
            "array shapes")
    require(all(a[k].dtype==np.bool_ for k in ("keep","strict","shortest","exact"))
            and a["e"].dtype==np.float32 and np.isfinite(a["e"]).all()
            and not (a["strict"]&~a["shortest"]).any() and not (a["exact"]&~a["strict"]).any(),
            "answer masks")
    require(a["short"].dtype==a["full"].dtype==np.uint8 and a["short"].max()<8
            and a["full"].max()<24 and np.take_along_axis(a["keep"],a["full"],1).all(),
            "reader choices")
    require(np.take_along_axis(a["keep"],a["e"].argmin(1)[:,None],1).all(),"energy rep")
    pos = (a["keep"]&a["strict"]).sum(1)
    pairs = pos*(a["keep"].sum(1)-pos)
    require(a["ordering"].dtype==np.int16 and (a["ordering"]>=0).all() and
            (a["ordering"][:,:,1]==pairs[:,None]).all() and
            (a["ordering"][:,:,0]<=2*pairs[:,None]).all(),"ordering bounds")
    timed = {}
    for method in ("short","archive","terminal"):
        seconds = np.asarray(v["timing"][method]["seconds"])
        require(seconds.shape==(12,) and (seconds>0).all() and np.isfinite(seconds).all(),"bad timing")
        timed[method] = float(seconds.mean()*1000/16)
    return a,timed


def compare(a,b):
    # Solver, reader fit, layout. Match solver and reader before reducing to layouts.
    if a.shape!=b.shape or a.ndim!=3 or a.shape[:2]!=(2,4):
        raise ValueError("use crossed, paired arrays")
    n = a.shape[-1]
    result = paired(a.reshape(-1,n),b.reshape(-1,n))
    diff = a.astype(float)-b
    base = diff.mean((1,2))*100
    reader = diff.mean((0,2))*100
    return dict(**result,solver_pp=base.tolist(),reader_pp=reader.tolist(),
                passed=bool(min(base)>0 and min(reader)>0
                            and result["low_pp"] is not None and result["low_pp"]>0))


def rates(v):
    return dict(pct=float(100*v.mean()),by_fit=v.sum(2).tolist())


def evaluate(arr,times):
    energy,early,whole = arr["e"],arr["short"],arr["full"]
    repeat = lambda v:np.broadcast_to(v[:,None],(2,4,v.shape[1]))
    ids = dict(archive=repeat(energy.argmin(2)),terminal=repeat(16+energy[:,:,16:].argmin(2)),
               early=repeat(energy[:,:,:8].argmin(2)),short=early.transpose(0,2,1))
    for j,key in enumerate(READERS):
        ids[key]=whole[:,:,j::len(READERS)].transpose(0,2,1)
    result = {}
    for key in ("strict","shortest","exact"):
        f = arr[key]
        selected = {k:np.take_along_axis(f,idx.transpose(0,2,1),2).transpose(0,2,1) for k,idx in ids.items()}
        selected["available"] = repeat(f.any(2))
        selected["available_42"] = repeat(f[:,:,:8].any(2))
        pairs = [(r,b) for r in ("short","joint") for b in
                 (("archive","early","terminal","private") if r=="short" else ("ownvotes","votes","own","private","archive"))]
        pairs.extend([("private","archive"),("ownvotes","votes"),("own","private"),("archive","terminal")])
        result[key] = dict(accuracy={m:rates(v) for m,v in selected.items()},
                  contrasts={f"{m}-{b}":compare(selected[m],selected[b]) for m,b in pairs})
    p = result["strict"]["contrasts"]
    speed = [row["archive"]/row["short"] for row in times]
    order = arr["ordering"]
    denom = order[:,:,0,1]
    mixed = denom>0
    ranking = {}
    for j,key in enumerate(READERS):
        errors = order[:,:,j::len(READERS),0].astype(float)
        # Each panel has equal weight conditional on at least one pair.
        per_panel = errors[mixed]/(2*denom[mixed][:,None])
        ranking[key] = dict(error_pct=float(per_panel.mean()*100),
                            by_fit_pct=(per_panel.mean(0)*100).tolist())
    return dict(metrics=result,primary=p["short-archive"],mechanism=p["joint-ownvotes"],
        efficiency_pass=bool(p["short-archive"]["passed"] and min(speed)>1),
        mechanism_pass=bool(all(p["joint-"+b]["passed"] for b in ("ownvotes","private","votes","own"))),
        mixed_by_solver=mixed.sum(1).tolist(),pairwise=ranking,timing_ms=times,speed_ratio=speed)


def report():
    train = training()
    jobs,cost = accounting(True)
    require(len(jobs)==4,"incomplete partitions")
    data,times = [],[]
    for s in BASE_SEEDS:
        first,last = [shard(jobs["score",train["job"],str(s),part],s,part,train)
                      for part in ("first","last")]
        data.append({k:np.concatenate([first[0][k],last[0][k]]) for k in first[0]})
        times.append({k:.5*(first[1][k]+last[1][k]) for k in first[1]})
    arr = {k:np.stack([item[k] for item in data]) for k in data[0]}
    return dict(training=train,testing_gpu_seconds=cost,solver_seeds=list(BASE_SEEDS),
          reader_seeds=list(FIT_SEEDS),testing_jobs={k[-2]+"_"+k[-1]:j for k,j in jobs.items()},
          order="Solver then reader. Four repeats of an energy policy refer to the same decision.",
          inference="Layout intervals conditional on trained fits. Means of separate deployments, no ensemble.",
          **evaluate(arr,times))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--training",action="store_true")
    args = p.parse_args()
    data = training() if args.training else report()
    args.out.write_text(json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+"\n")
    if args.training:
        for s,grp in data["models"].items():
            print(s,{k:[v["selected"] for v in a["dev"].values()] for k,a in grp.items()})
    else:
        print({m:round(v["pct"],4) for m,v in data["metrics"]["strict"]["accuracy"].items()})
        print(data["primary"],data["mechanism"],data["timing_ms"])
