"""Cohort-external comparison to spending an additional native macro."""
import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.anchor_revision.trm_actions import describe, interval, make_edit
from experiments.anchor_revision.trm_data import parser, setup, warm
from experiments.decision_stability.model import sha256


@torch.inference_mode()
def main():
    p=parser()
    p.add_argument("--replication",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    args=p.parse_args()
    model, original=setup(args)
    manifest=Path(__file__).parents[1]/"parallel_hypotheses_learned/fresh-manifest.json"
    assert sha256(args.replication)==json.loads(manifest.read_text())["file_sha256"]
    new=np.load(args.replication)
    x,y,ids=(new["dev_"+k][:256] for k in ("x","y","ids"))
    assert not set(ids).intersection(np.concatenate([original[s+"_ids"] for s in ("train","cal","dev","ood")]))
    weight=model.inner.lm_head.weight.detach().bfloat16().float().cpu().numpy().astype(np.float64)
    chunks=[]
    rows=[]
    start=time.monotonic()
    def choose(z,x):
        valid,_,_,conf,_=describe(z,x)
        return np.where(valid,conf,-np.inf).argmax(1),valid.any(1)
    def noise_for(u,seed):
        return np.stack([np.random.default_rng(int(str(v)[:16],16)^seed).normal(size=weight.shape[1]) for v in u])
    for off in range(0,len(x),args.batch):
        sl=slice(off,off+args.batch)
        s,b,z=warm(model,x[sl],args.device)
        chunks.append(z)
        pos,active=choose(z,x[sl])
        arms={"native":s}
        for name,direction,seed in (("null","null",0),("null2","null",91171),("dampen","dampen",0),("strengthen","strengthen",0)):
            child,norm,margin,applies=make_edit(s,z[:,-1],pos,active,direction,weight,model.inner.puzzle_emb_len,noise_for(ids[sl],seed))
            same=(model.readout(child).argmax(-1).cpu().numpy()==z[:,-1].argmax(-1)).all(1)
            if not (same.all() and np.isfinite(norm).all()):
                raise ValueError("failed edit certification")
            arms[name]=child
        bits=[dict(id=str(i)) for i in ids[sl]]
        for name,state in arms.items():
            for t in range(9,25 if name=="native" else 17):
                state,logits=model.step(state,b)
                if t in (16,17,24):
                    exact=(logits.argmax(-1).cpu().numpy()==y[sl]).all(-1)
                    for row,ok in zip(bits,exact):
                        row[name+str(t)]=bool(ok)
        rows.extend(bits)
    np.savez_compressed(args.cache/"replication.npz",x=x,y=y,ids=ids,logits=np.concatenate(chunks),
                        native16=np.array([r["native16"] for r in rows]))
    times = {"edit":[],"native_macro":[]}
    for off in range(16):
        s,b,z=warm(model,x[off:off+1],args.device)
        for measure in (("edit","native_macro") if off%2==0 else ("native_macro","edit")):
            if args.device=="mps":
                torch.mps.synchronize()
            t0=time.perf_counter()
            if measure=="edit":
                pos,active=choose(z,x[off:off+1])
                c,*_=make_edit(s,z[:,-1],pos,active,"null",weight,model.inner.puzzle_emb_len,noise_for(ids[off:off+1],0))
                model.readout(c).argmax(-1).cpu()
            else:
                model.step(s,b)[1].argmax(-1).cpu()
            times[measure].append(1000*(time.perf_counter()-t0))
    counts={k:sum(v[k] for v in rows) for k in rows[0] if k!="id"}
    diff=np.array([int(r["null16"])-int(r["native17"]) for r in rows])
    out=dict(n=len(rows),counts=counts,primary=dict(effect=diff.mean(),ci=interval(diff),
        gains=int((diff>0).sum()),losses=int((diff<0).sum())),ms_batch_one=times,
        source=sha256(__file__),helper=sha256(Path(__file__).with_name("trm_actions.py")),
        weights=sha256(args.weights), data=sha256(args.replication),device=args.device,
        seconds=time.monotonic()-start,rows=rows)
    with gzip.open(args.out/"trm-replication.json.gz","wt") as f:
        json.dump(out,f,separators=(",",":"))
    print(counts,out["primary"],flush=True)


if __name__=="__main__":
    main()
