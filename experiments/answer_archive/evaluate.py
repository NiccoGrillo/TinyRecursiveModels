"""Run locked readers on Isambard. Write indices before joining any labels."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

import budget
from io_utils import digest, start, save_json, table, manifest
from fit import signature, STEPS, model_for, forward
from reader import Reader
from choices import ProbeContext, panel, baselines, NAMES, PARTS, READERS, SEEDS

BATCH = 16
HERE = Path(__file__).resolve().parent


class JointProbe(ProbeContext,Reader):
    pass


def read(path):
    return json.loads(path.read_text())


def require(ok, name):
    if not ok:
        raise ValueError(name)


def load_models(src, seed):
    cfg = read(src/"config.json")
    done = read(src/"done.json")
    trained = signature()
    require(cfg==done["config"] and cfg["seed"]==seed and cfg["steps"]==STEPS
            and cfg["arms"]==list(READERS) and
            {k:v for k,v in trained.items() if k not in ("evaluate.py","choices.py","budget.py")}==cfg["code"],
            "reader identity")
    models, lineage = {}, {}
    for arm,fit in zip(READERS,done["fits"],strict=True):
        path = src/f"{arm}_{STEPS}.pt"
        require(fit["seed"]==seed and fit["steps"]==STEPS and fit["arm"]==arm
                and digest(path)==fit["ema_sha"], "missing or altered EMA")
        saved = torch.load(path,weights_only=True,map_location="cpu")
        require((saved["config"],saved["step"],saved["arm"],saved["schedule"])==
                (cfg,STEPS,arm,fit["schedule"]), "wrong payload")
        model = (JointProbe(arm).cuda().to(memory_format=torch.channels_last) if arm=="joint"
                 else model_for(arm,seed)).eval()
        model.load_state_dict(saved["ema"],strict=True)
        models[arm] = model
        lineage[arm] = dict(ema=fit["ema_sha"],energy=float(torch.nn.functional.softplus(model.cost)),
                            counts=model.frequency.detach().tolist())
    require(len({x["schedule"] for x in done["fits"]})==1,"schedule mismatch")
    return models,dict(fit=src.name,done_sha=digest(src/"done.json"),models=lineage)


def visible_panel(values,width):
    if width==8:
        return panel(values)
    require(width==32 and values.shape[:4]==(3,4,1024,32),"wide pack")
    return np.ascontiguousarray(values[0,[0,1,3]].swapaxes(0,1).reshape(1024,96,*values.shape[4:]))


def load_panel(folder,seed,part):
    source = read(folder/"predict.json")
    meta = source["runs"][str(seed)]
    wide = part=="wide"
    n,width = (1024,32) if wide else (8192,8)
    offset = 0 if wide else n*PARTS.index(part)
    require(source["part"]==part and source["job"]==folder.name and source["split"]=="test"
            and source["checkpoint"]==20000 and source["table_sha"]==manifest("test")["sha256"]
            and meta["seed"]==seed and meta["size"]==n and meta["start"]==offset
            and meta["names"][0]=="never" and meta["k"]==width and meta["root"]==7072200+seed+100000*wide
            and meta["checked_first"],"wrong cohort")
    raw = folder/f"private_{seed}.npz"
    idx = folder/f"outcomes_{seed}.npz"
    require(digest(raw)==meta["private_sha"] and digest(idx)==meta["outcomes_sha"],"changed archive")
    with np.load(raw,allow_pickle=False) as f:
        grids = f["grids"]
        require(hashlib.sha256(grids[0,:,:,::2].tobytes()).hexdigest()==meta["protected_sha"],
                "protected lanes")
        y = visible_panel(grids,width)
        del grids
    # The only array read from the scored archive is the solver's own energy.
    with np.load(idx,allow_pickle=False) as f:
        e = visible_panel(f["energy"],width)
    require(y.shape==(n,width*3,900) and y.dtype==np.uint8 and y.max()<=5
            and e.shape==(n,width*3) and e.dtype==np.float32 and np.isfinite(e).all(),"input panel")
    provenance = dict(job=folder.name,source_sha=digest(folder/"predict.json"),
                      grids=meta["private_sha"],energy_file=meta["outcomes_sha"])
    return torch.as_tensor(y,device="cuda"),torch.as_tensor(e,device="cuda"),provenance


def elapsed():
    torch.cuda.synchronize()
    return time.perf_counter()


def run_batch(models,alternate,x,y,e):
    ids = baselines(y,e)
    for arm,m in models.items():
        d = forward(m,x,y,e)
        if not bool(torch.isfinite(d.score).all() & torch.isfinite(d.extent).all()):
            raise ValueError("nonfinite choice")
        ids[arm] = d.choose()
        ids[arm+"_nocount"] = d.choose(omit_extent=True)
    d = forward(models["joint"],x,y,e,shuffle=True)
    require(bool(torch.isfinite(d.score).all()),"nonfinite shuffle")
    ids["shuffle"] = d.choose()
    for mode in ("anchored","others"):
        models["joint"].intervention = mode
        d = forward(models["joint"],x,y,e)
        require(bool(torch.isfinite(d.score).all()),"nonfinite probe")
        ids[mode] = d.choose()
    models["joint"].intervention = None
    for arm,m in alternate.items():
        d = forward(m,x,y,e)
        require(bool(torch.isfinite(d.score).all()),"nonfinite crossed fit")
        ids[arm+"_crossfit"] = d.choose()
    return torch.stack([ids[k] for k in NAMES])


def benchmark(models,x,y,e):
    """Measure separate selection and full-grid retrieval on resident 16-panel batches."""
    result = {}
    rows = torch.arange(BATCH,device="cuda")
    for arm,m in models.items():
        def decide(i):
            sl = slice(i*BATCH,(i+1)*BATCH)
            index = forward(m,x[sl],y[sl],e[sl]).choose()
            return y[sl][rows,index]
        decide(0)
        elapsed()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for i in range(24):
            t = elapsed()
            decide(i)
            times.append(elapsed()-t)
        result[arm] = dict(seconds=times,batch=BATCH,extra_peak=torch.cuda.max_memory_allocated()-before)
    return result


@torch.no_grad()
def evaluate(data,run,args):
    start(run,697661)
    require(len(args)==7 and len(set(args))==7 and all(j.isdecimal() for j in args),"job identifiers")
    test = table(data,"test","question")
    code = dict(signature(),**{"score.slurm":digest(HERE/"score.slurm")})
    dev = table(data,"dev","question")
    provenance,selected,budgets = {},{},{}
    fits = [load_models(data.parent/"readers"/args[i],s) for i,s in enumerate(SEEDS)]
    for i,seed in enumerate(SEEDS):
        models,details = fits[i]
        details["parts"] = {}
        details["standalone"] = budget.speed(data,dev,models["private"],seed)
        prefixes = {}
        choices = []
        for j,part in enumerate(PARTS):
            x = test[j*8192:(j+1)*8192]
            y,e,info = load_panel(run.parent/args[2+2*i+j],seed,part)
            if j==0:
                details["timing"] = benchmark(models,x,y,e)
            pieces = []
            tic = elapsed()
            for a in range(0,len(x),BATCH):
                sl = slice(a,a+BATCH)
                pieces.append(run_batch(models,fits[1-i][0],x[sl],y[sl],e[sl]))
            decisions = torch.cat(pieces,1)
            info["seconds"] = elapsed()-tic
            require(decisions.shape==(len(NAMES),8192) and
                    bool((decisions>=0).all() & (decisions<24).all()),"choice bounds")
            choices.append(decisions.byte().cpu().numpy())
            partial = budget.evaluate_bank(models["private"],x,y,e,8,BATCH)
            require(np.array_equal(choices[-1][NAMES.index("private")],partial["8_168"]),
                    "full-depth private decisions")
            for key,ids in partial.items():
                prefixes.setdefault(key,[]).append(ids)
            details["parts"][part] = info
            print("recorded",seed,part,info["seconds"])
            del x,y,e
        selected[f"seed_{seed}"] = np.concatenate(choices,axis=1)
        for key,pieces in prefixes.items():
            budgets[f"main_{seed}_{key}"] = np.concatenate(pieces)
        y,e,info = load_panel(run.parent/args[6],seed,"wide")
        for key,ids in budget.evaluate_bank(models["private"],test[:1024],y,e,32,4).items():
            budgets[f"wide_{seed}_{key}"] = ids
        details["parts"]["wide"] = info
        del y,e
        provenance[str(seed)] = details
        del models
    dest = run/"groups.npz"
    np.savez_compressed(dest,**selected)
    np.savez_compressed(run/"budgets.npz",**budgets)
    save_json(run/"score.json",dict(code=code,job=run.name,table=manifest("test")["sha256"],
              order=list(NAMES),runs=provenance,choices_sha=digest(dest),
              budgets_sha=digest(run/"budgets.npz")))
    print("complete",run.name)


if __name__=="__main__":
    evaluate(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:])
