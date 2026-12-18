"""Frozen simple schedule, retaining the actual pre-second-pair evidence."""
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.adaptive_depth.replicate import arguments
from experiments.adaptive_depth.roll import atomic
from experiments.anchor_revision.trm_data import setup
from experiments.decision_stability.model import sha256
from experiments.live_pairing.execute import solve, SIZE, WIDTH

HERE = Path(__file__).parent
FILES = ("BANK.md","inputs.py","cohort.json","ids.json.gz","run.slurm","bank.py",
         "../live_pairing/execute.py","../live_pairing/choice.py","../adaptive_depth/roll.py",
         "../adaptive_depth/schedule.py","../conditional_response/trajectories.py",
         "../anchor_revision/trm_data.py","../decision_stability/model.py")


def sources(extra=()):
    return {f:sha256(HERE/f) for f in (*FILES,*extra)}


def read(a,key,base):
    spec = json.loads((HERE/"cohort.json").read_text())
    assert sha256(HERE/"ids.json.gz")==spec["ids"]
    assert sha256(HERE/"inputs.py")==spec["generator"]
    file = a.fresh/(key+".npz")
    assert sha256(file)==spec["files"][key]
    with np.load(file,allow_pickle=False) as io:
        ids = io["ids"].tolist()
        assert ids==json.loads(gzip.decompress((HERE/"ids.json.gz").read_bytes()))[key]
        assert not set(ids)&set(base["train_ids"].tolist()+base["cal_ids"].tolist())
        x,y = io["x"],io["y"]
    assert x.shape==y.shape==(spec["sizes"][key],81)
    assert np.all((x==1)|(x==y)) and y.min()==2 and y.max()==10
    return x,y


def init(a):
    assert sha256(a.config)=="811e64a1fa2e923e601791339b736bb3bab8bd350778ba116908d7965c021777"
    model,base = setup(a)
    warm = solve(model,base["cal_x"][:WIDTH],("current",),{})["calls"]
    return model,base,dict(mode=a.mode,checkpoint=sha256(a.weights),config=sha256(a.config),
                           warm=warm,device=torch.cuda.get_device_name(),torch=str(torch.__version__))


def arrays(q,x,y,start):
    """The schedule is complete before y is supplied. Preserve full precision."""
    r = q["fork"]
    idx = r["rows"]
    h = r["history"].cpu().numpy()
    assert h.dtype==np.float32 and np.isfinite(h).all()
    return dict(index=idx+start,x=x[idx],y=y[idx],hist=h,
                prior=r["prior_grid"][0].cpu().numpy().astype(np.uint8),
                post=r["post_grid"][0].cpu().numpy().astype(np.uint8),
                final=q["grid"][0,idx].astype(np.uint8),confidence=q["best"][0,idx].cpu().numpy())


def flags(data):
    x,y = data["x"],data["y"]
    h = data["hist"].argmax(-1)+2
    g = np.where(x[:,None]==1,h,x[:,None])
    all_grids = np.concatenate((g,data["prior"][:,None]),axis=1)
    right = all_grids==y[:,None]
    return ~right.all(2).any(1),((x==1)&~right.any(1)).any(1)


@torch.inference_mode()
def main():
    a = arguments()
    t = perf_counter()
    model,base,meta = init(a)
    meta.update(sources=sources(),parts={})
    for key in ("train","cal"):
        x,y = read(a,key,base)
        n = len(x)//(SIZE*4)
        assert n*SIZE*4==len(x)
        chunks,logs = [],[]
        for j in range(a.mode*n,(a.mode+1)*n):
            s = slice(j*SIZE,(j+1)*SIZE)
            torch.cuda.synchronize()
            tic = perf_counter()
            q = solve(model,x[s],("current",),{})
            torch.cuda.synchronize()
            elapsed = perf_counter()-tic
            part = arrays(q,x[s],y[s],s.start)
            chunks.append(part)
            logs.append(dict(wave=j,seconds=elapsed,active=int(q["work"].sum()),calls=q["calls"],
                             rows=len(part["index"])))
            if (j+1)%4==0:
                print(key,j+1,"waves elapsed",round(perf_counter()-t,1),flush=True)
        data = {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
        assert (np.diff(data["index"])>0).all()
        file = a.out/(key+".npz")
        np.savez(file,**data)
        meta["parts"][key] = dict(rows=len(data["index"]),sha=sha256(file),waves=logs)
    meta.update(peak_cuda=torch.cuda.max_memory_allocated(),seconds=perf_counter()-t)
    atomic(a.out/"bank.json",meta)
    print("bank",sha256(a.out/"bank.json"),flush=True)


if __name__=="__main__":
    main()
