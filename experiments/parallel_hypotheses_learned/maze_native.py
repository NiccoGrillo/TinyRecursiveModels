"""Warm-start every maze arm with the same endpoint-trained native TRM."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from experiments.parallel_hypotheses_worlds.native import batch_for, load_adapter, steps, sha


def objective(z,y,x):
    weight=torch.where(x==2,.25,1.)
    per=F.cross_entropy(z.float().flatten(0,1),y.flatten(),reduction="none").reshape_as(y)
    return (per*weight).sum()/weight.sum()


def main():
    p=argparse.ArgumentParser()
    for k in ("config","weights","data","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(4);torch.manual_seed(7181)
    assert sha(a.data)=="4dc0f91a7b77d65ad94b7e3d466225ba15b46ab0e99dbd8154fc3c54369c8d87"
    adapter=load_adapter(a.weights,a.config,torch.device("cuda"))
    model=adapter.model;model.requires_grad_(True);model.eval()
    # The one puzzle identifier is constant and its embedding is a native sparse buffer.
    params=[v for v in model.parameters() if v.requires_grad]
    optim=torch.optim.AdamW(params,lr=.0003,weight_decay=.01)
    z=np.load(a.data);x=torch.from_numpy(z['train_x']).long().cuda();y=torch.from_numpy(z['train_y']).long().cuda()
    n=len(x)-256;history=[];best=(-1,-float('inf'));rng=torch.Generator().manual_seed(14293)
    start=perf_counter()
    for step in range(1,1537):
        ix=torch.randint(n,(16,),generator=rng)
        b=batch_for(x[ix]);s=adapter.initial(b)
        # Vary the supervised horizon; only the last native macro is differentiated.
        for _ in range((step-1)%8):s,_=adapter.step(s,b)
        _,pred,_=model.inner(s,b)
        loss=objective(pred,y[ix],x[ix])
        optim.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,1.)
        optim.step()
        if step%128==0:
            with torch.no_grad():
                preds=[]
                for v in x[n:].split(16):
                    b=batch_for(v);_,out=steps(adapter,adapter.initial(b),b,8);preds.append(out)
                pred=torch.cat(preds)
                exact=int((pred.argmax(-1)==y[n:]).all(1).sum());ce=float(objective(pred,y[n:],x[n:]))
            history.append(dict(step=step,cal_exact=exact,cal_loss=ce,train_loss=float(loss.detach()),seconds=perf_counter()-start))
            if (exact,-ce)>best:
                best=(exact,-ce)
                torch.save(model.state_dict(),a.out/'maze-base.tmp');(a.out/'maze-base.tmp').replace(a.out/'maze-base.pt')
            print(history[-1],flush=True)
            if len(history)>=3 and min(r['cal_exact'] for r in history[-3:])>=253:break
    (a.out/'prep.json').write_text(json.dumps(dict(history=history,initial_weights=sha(a.weights),best_sha=sha(a.out/'maze-base.pt'),
        data_sha=sha(a.data),source_sha=sha(Path(__file__)),wall_seconds=perf_counter()-start)))


if __name__=='__main__':main()
