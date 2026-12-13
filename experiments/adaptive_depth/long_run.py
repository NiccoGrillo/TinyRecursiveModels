"""Separate fixed-width diagnostic. One uninterrupted track from 6 to 126."""
import json
from time import perf_counter

import numpy as np
import torch

from experiments.anchor_revision.trm_data import setup
from experiments.decision_stability.model import sha256
from .fit import estimates,restore
from .roll import HERE,N,infos,metadata,observe,parse,prefix,trial,atomic


@torch.no_grad()
def track(model,x,y):
    b,old,prev,s,p,c,g,stop = prefix(model,x)
    f = infos(model,s,old,p,prev,b["inputs"],6)
    guesses,scores = [g],[c]
    children = [observe(trial(model,s,b,p,k)[1],b["inputs"]) for k in range(2)]
    for _ in range(120):
        s,z = model.step(s,b)
        _,score,grid = observe(z,b["inputs"])
        guesses.append(grid)
        scores.append(score)
    # First access to labels. All counterfactual predictions are complete.
    truth = torch.as_tensor(y,device="cuda")
    def count(items):
        return (torch.stack(items,1)==truth[:,None]).sum(-1).byte()
    return dict(stop=stop,features=f,counts=count(guesses),score=torch.stack(scores,1),
                pair=count([v[2] for v in children]),pc=torch.stack([v[1] for v in children],1))


def main():
    args = parse()
    assert args.mode=="tail"
    model,_ = setup(args)
    meta,models = restore(args.fit)
    assert all(meta["data"][k]==v for k,v in metadata(args).items())
    manifest = json.loads((HERE/"cohort.json").read_text())
    with np.load(args.fresh,allow_pickle=False) as io:
        assert io["ids"].tolist()==manifest["ids"]
        x,y = io["x"],io["y"]
    start = perf_counter()
    parts = []
    for i in range(0,len(x),N):
        batch = track(model,x[i:i+N],y[i:i+N])
        parts.append({k:v.cpu().numpy() for k,v in batch.items()})
        if (i+N)%1024==0:
            print("to 126",i+N,round(perf_counter()-start,1),flush=True)
    data = {k:np.concatenate([part[k] for part in parts]) for k in parts[0]}
    values = estimates(data.pop("features"),meta,models)
    data.update({"v"+k:v for k,v in values.items()})
    assert all(np.isfinite(v).all() for v in data.values())
    file = args.out/"track.npz"
    np.savez_compressed(file,**data)
    atomic(args.out/"track.json",dict(data=metadata(args),outcome=sha256(file),
           fit=sha256(args.fit/"fit.json"),sources={k:sha256(HERE/k) for k in
               ("TAIL.md","tail.slurm","long_run.py","fit.py","roll.py")},
           n=len(x),elapsed=perf_counter()-start,peak_cuda=torch.cuda.max_memory_allocated()))
    print("track ready",sha256(file),flush=True)


if __name__=="__main__":
    main()
