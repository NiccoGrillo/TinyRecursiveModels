"""Generate off-line fitting histories with the successful first intervention fixed."""
from time import perf_counter
import numpy as np
import torch

from experiments.adaptive_depth.roll import atomic
from experiments.decision_stability.model import sha256
from experiments.recurrent_repair.control import solve
from experiments.recurrent_repair.proposals import propose
from .common import args, init, read, B
from .prefix import prefix


def parity(q,model,nets,x):
    old = solve(model,x,nets,("double-17",))
    a,b = [old["info"][t] for t in (0,2)]
    ids = q["ids"]
    assert np.array_equal(ids,b["ids"])
    assert np.array_equal(old["work"][0].clip(max=18),q["work"])
    idx = np.searchsorted(a["ids"],ids)
    obs = q["obs"]
    assert np.array_equal(a["ids"][idx],ids)
    assert torch.equal(a["trial"][0,idx],obs["edit"])
    assert torch.equal(a["cand"][0,idx],q["raw"])
    assert torch.equal(b["prior"][0],q["prior"])
    pair = propose(obs["x"],obs["h"][:,2],obs["z"].softmax(-1),"shift-4")
    assert torch.equal(pair,b["trial"][0])


def arrays(q,x,y,start):
    obs = {k:v.cpu().numpy() for k,v in q["obs"].items()}
    assert all(np.isfinite(v).all() for v in obs.values())
    idx = q["ids"]
    assert np.array_equal(obs["x"],x[idx])
    changed = obs["edit"]!=obs["x"][:,None]
    assert np.all(changed.sum(-1)==5) and np.all(~changed | (obs["x"][:,None]==1))
    assert ((obs["edit"][:,0]!=obs["edit"][:,1]).sum(1)==1).all()
    return dict(**obs,y=y[idx],index=idx+start,
                raw=q["raw"].cpu().numpy().astype(np.uint8),
                archive=q["prior"].cpu().numpy().astype(np.uint8))


@torch.inference_mode()
def main():
    a = args()
    assert a.mode<4
    start = perf_counter()
    model,nets,base,meta = init(a)
    meta.update(parts={})
    for key in ("train","cal"):
        x,y = read(a,key,base)
        size = len(x)//(4*B)
        assert size*4*B==len(x)
        pieces,logs = [],[]
        for i in range(size):
            j = size*a.mode+i
            sl = slice(j*B,(j+1)*B)
            q = prefix(model,x[sl],nets)
            if i==0:
                parity(q,model,nets,x[sl])
            data = arrays(q,x[sl],y[sl],sl.start)
            pieces.append(data)
            n = len(q["ids"])
            assert np.all(q["work"].reshape(-1,64).sum(1)+q["remaining"]==1024)
            cost = int(q["work"].sum())-4*n
            assert cost<=64*q["calls"]
            logs.append(dict(wave=j,active=cost,padded=64*q["calls"],first=q["first"],
                            rows=n,parity=i==0,reads=q["reads"],padded_reads=q["padded_reads"]))
            if i%4==0:
                print(key,j,n,round(perf_counter()-start,1),flush=True)
        merged = {k:np.concatenate([d[k] for d in pieces]) for k in pieces[0]}
        path = a.out/(key+".npz")
        np.savez(path,**merged)
        hidden = (merged["raw"]==merged["y"][:,None]).all(-1).any(1)
        prior = (merged["archive"]==merged["y"]).all(-1)
        meta["parts"][key] = dict(rows=len(prior),failed=int((~hidden&~prior).sum()),
                                  waves=logs,sha=sha256(path))
        del pieces,merged
    meta.update(seconds=perf_counter()-start,peak_cuda=torch.cuda.max_memory_allocated())
    atomic(a.out/"bank.json",meta)


if __name__=="__main__":
    main()
