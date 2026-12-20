"""Evaluate the locked conditional comparison on Isambard via score.slurm."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from backbone import step, energy, fresh
from branches import Branches, load_base, prime, SEEDS, ARMS
from checks import require, validate
from feedback import SCORER, verify
from io_utils import sources, save_json, start, table, manifest, digest
from metrics import score
from paired_rollout import METHODS, run

HERE = Path(__file__).resolve().parent
FITS = {17: ("9666880","9666882"), 53: ("9666883","9666884")}
ATTEMPT = {17: 7072217, 53: 7072253}
DEV = {"9666880":"59d3573cd3d37e56dd3dae7e72405dd7ed5c3a61cdc27dc9786169c13075111b",
       "9666882":"69550933d3bb050c82ab6a50865c2a7291d01cf1949ba006067a3fb7c5f1989b",
       "9666883":"45967583d0679858b240e6bb1d75e5a25399c4a46e0ff85eb90180aeaf3b9cd2",
       "9666884":"1a3fe1f0c336197d65389a1c55427e4052d82d0610743642b6379fad3fc9e9f0"}


def read(p):
    return json.loads(p.read_text())


def code():
    files = ("score.slurm","SCORING.md")
    return dict(sources(), **{file:digest(HERE/file) for file in files})


def load(data,seed,checkpoint):
    sem = code()
    base = load_base(data,seed)
    names = FITS[seed]
    pair, identity = [], []
    for arm,j in zip(ARMS,names,strict=True):
        folder = data.parent/"fits"/j
        cfg = read(folder/"config.json")
        require(cfg["arm"]==arm and cfg["seed"]==seed and cfg["seed_fit"]==list(SEEDS[seed])
                and cfg["audit"]=="9666873" and cfg["scorer"]==SCORER and cfg["steps"]==20000
                and cfg["train"]==manifest("train")["sha256"]
                and cfg["dev"]==manifest("dev")["sha256"], "wrong fit")
        require(all(sem[k]==v for k,v in cfg["code"].items()), "original sources changed")
        if checkpoint==20000:
            done = read(folder/"done.json")
            require((done["arm"],done["seed"],done["steps"])==(arm,seed,checkpoint),
                    "wrong termination")
            expected = done["ema_sha"]
        else:
            require(checkpoint==10000, "checkpoint")
            expected = DEV[j]
        path = folder/f"ema_{checkpoint}.pt"
        require(expected==digest(path), "bad checkpoint")
        state = torch.load(path,weights_only=True,map_location="cpu")
        require(state["step"]==checkpoint and json.loads(json.dumps(state["config"]))==cfg,
                "checkpoint configuration")
        if checkpoint==20000:
            require(state["schedule_sha"]==done["schedule_sha"] and state["draws"]==done["draws"],
                    "training order")
        identity.append(dict(fit=j,arm=arm,ema=expected,schedule=state["schedule_sha"]))
        model = Branches(base,arm).cuda().eval()
        model.controller.load_state_dict(state["ema"],strict=True)
        prime(model)
        pair.append(model)
    require(identity[0]["schedule"]==identity[1]["schedule"], "unmatched fits")
    return pair,identity


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def direct(pair,x,k,method,seed):
    """Time one standalone model plus answer selection, with no cross-model reuse."""
    torch.cuda.manual_seed(seed)
    n = len(x)
    model = pair[1] if method=="temporal" else pair[0]
    if method=="plain":
        base = model.base
        inp = base.input_embeddings(x).repeat(k,1,1)
        z = fresh(base,inp)
        for t in range(168):
            z = step(base,z,inp)
        e = energy(base,z,inp).view(k,n).T.contiguous()
        grid = base.decode(z).argmax(-1).unflatten(0,(k,n)).transpose(0,1)
    else:
        state = model.start(x,k)
        for i in range(4):
            out = model(x,state,mode="never" if method=="never" else "policy")
            state = out.state
        e = torch.stack((out.native.energy,out.acted.energy),1).flatten(0,1).T.contiguous()
        grid = torch.stack((out.native.grid(),out.acted.grid()),1).flatten(0,1).transpose(0,1)
    return grid[torch.arange(n,device=x.device),e.argmin(1)]


def speeds(pair,dev,draw):
    reads = {}
    for k in (2,4,8,16,32):
        for method in ("plain","never","peer","temporal"):
            direct(pair,dev[:4],k,method,draw+303)
            torch.cuda.reset_peak_memory_stats()
            secs = []
            for j in range(6):
                t = clock()
                direct(pair,dev[j*4:j*4+4],k,method,draw+100*j)
                secs.append(clock()-t)
            reads[f"{method}_{k}"] = dict(batch=4, seconds=secs,
                                            peak_bytes=torch.cuda.max_memory_allocated())
    return reads


def segment(pair,inputs,k,batch,root,offset,verify_first):
    require(len(inputs)%batch==0 and offset%batch==0, "uneven pack")
    out = None
    work, secs = [], []
    torch.cuda.reset_peak_memory_stats()
    for i in range(0,len(inputs),batch):
        sample = inputs[i:i+batch]
        tick = root+100*((i+offset)//batch)
        start_t = clock()
        stats,charge = run(pair,sample,k,tick,verify=verify_first and i==0)
        secs.append(clock()-start_t)
        work.append(charge)
        if out is None:
            out = {}
            for key, x in stats.items():
                shape = (*x.shape[:2],len(inputs),*x.shape[3:])
                out[key] = np.empty(shape,x.cpu().numpy().dtype)
        for key,x in stats.items():
            out[key][:,:,i:i+batch] = x.cpu().numpy()
        if (i+batch)%256==0 or i==0:
            print("rollouts",offset,k,i+batch,round(sum(secs),3))
    m = len(out["grid"])
    out["changed"] = validate(out,k,m,len(inputs),raw=True)
    stats = dict(root=root,start=offset,size=len(inputs),k=k,batch=batch,checked_first=verify_first,
                 names=METHODS[:m],seconds=float(sum(secs)),peak_bytes=torch.cuda.max_memory_allocated(),
                 calls=np.array(work).sum(0).tolist())
    return out,stats


def panel(pair,inputs,dev,seed,part):
    root = ATTEMPT[seed]
    if part=="smoke":
        return segment(pair,dev[:256],8,16,root+400000,0,True)
    if part=="wide":
        return segment(pair,inputs[:1024],32,4,root+100000,0,True)
    require(part in ("first","last"), "unknown partition")
    offset = 0 if part=="first" else 8192
    return segment(pair,inputs[offset:offset+8192],8,16,root,offset,True)


def finish(data,folder,split,seed,answers,meta,x):
    """Open evaluation answers only after all choices for this seed and partition."""
    from evaluators import maze_path
    verify()
    y = table(data,split,"answer")
    n,k,off = meta["size"],meta["k"],meta["start"]
    grids = answers.pop("grid")
    m,d = grids.shape[:2]
    sliced = slice(off,off+n)
    labels = score(grids.reshape(m*d,n,k,900),x[sliced].cpu().numpy(),
                   y[sliced].cpu().numpy(),maze_path)
    for name,value in labels.items():
        answers[name] = value.reshape(m,d,n,k)
    validate(answers,k,m,n)
    np.savez_compressed(folder/f"outcomes_{seed}.npz",**answers)
    np.savez_compressed(folder/f"private_{seed}.npz",grids=grids)
    meta.update(outcomes_sha=digest(folder/f"outcomes_{seed}.npz"),
                private_sha=digest(folder/f"private_{seed}.npz"),
                protected_sha=hashlib.sha256(grids[0,:,:,::2].tobytes()).hexdigest())
    # Compact integrity readout. The report uses per-layout flags and energies.
    for i,name in enumerate(meta["names"]):
        chosen = np.take_along_axis(answers["strict"][i],answers["winner"][i,...,None],-1)
        print("decisions",seed,name,chosen.sum((1,2)).tolist(),
              "edits",answers["take"][i].sum((1,2)).tolist())


def evaluate(data,folder,part,which):
    start(folder,76501)
    split = "dev" if part=="smoke" else "test"
    checkpoint = 10000 if split=="dev" else 20000
    seeds = tuple(FITS) if part in ("smoke","wide") else (int(which),)
    verify()
    dev = table(data,"dev","question")
    x = dev if split=="dev" else table(data,split,"question")
    runs = {}
    for seed in seeds:
        pair,identity = load(data,seed,checkpoint)
        print("loaded",part,identity)
        # Native warm-up plus a second, wider parity probe before any test.
        run(pair,dev[:16],8,ATTEMPT[seed]+201000,verify=False)
        if part=="smoke":
            run(pair,dev[:4],32,ATTEMPT[seed]+210000,verify=True)
            print("width 32 reference replay passed",seed)
        arr,meta = panel(pair,x,dev,seed,part)
        meta.update(fits=identity,seed=seed)
        if part=="wide":
            meta["timing"] = speeds(pair,dev,ATTEMPT[seed]+300000)
        finish(data,folder,split,seed,arr,meta,x)
        runs[str(seed)] = meta
        del arr, pair
    save_json(folder/"predict.json",dict(code=code(),scorer=SCORER,job=folder.name,split=split,
              table_sha=manifest(split)["sha256"],checkpoint=checkpoint,part=part,runs=runs))
    print("complete",folder.name,part,which)


if __name__=="__main__":
    evaluate(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
