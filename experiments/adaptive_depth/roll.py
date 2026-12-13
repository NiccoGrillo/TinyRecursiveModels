"""Potential outcomes at fixed shape, exact position and fixed precision."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.anchor_revision.trm_data import batch_for, setup
from experiments.conditional_response.trajectories import probability
from experiments.decision_stability.model import sha256, State

HERE = Path(__file__).parent
DEPTHS = (6,10,14,18,22,26)
N = 64
VARIANTS = ((0,1),(0,2),(3,4))


def parse():
    p = argparse.ArgumentParser()
    for name in ("weights","config","data","fresh","out","fit"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--mode",required=True)
    args = p.parse_args()
    args.batch = N
    args.device = "cuda"
    if not torch.cuda.is_available():
        raise ValueError("This study runs on allocated Isambard GPUs")
    assert sha256(args.config)=="811e64a1fa2e923e601791339b736bb3bab8bd350778ba116908d7965c021777"
    assert sha256(args.fresh)==json.loads((HERE/"cohort.json").read_text())["held_sha"]
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return args


def atomic(path,data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def observe(z,x):
    p = probability(z)
    blank = x==1
    confidence = (p.amax(-1)*blank).sum(-1)/blank.sum(-1)
    return p,confidence,z.argmax(-1)


def ready(p,prev,x):
    blank = x==1
    same = ((p.argmax(-1)==prev.argmax(-1))|~blank).all(-1)
    return same & (p.amax(-1).masked_fill(~blank,1).amin(-1)>.90)


def infos(model,state,old,p,prev,x,depth):
    """Parent-only observables. No branch confidence or labels can enter here."""
    mask = x==1
    blank = mask.float()
    def avg(v):
        return (v*blank).sum(-1)/blank.sum(-1)
    def summary(v):
        return [avg(v), v.masked_fill(~mask,torch.inf).amin(-1),
                v.masked_fill(~mask,-torch.inf).amax(-1),avg(v.square()),
                v.masked_fill(~mask,torch.inf).kthvalue(5,dim=-1).values]
    top = p.topk(2,-1).values
    gap = top[...,0]-top[...,1]
    entropy = -(p*p.clamp_min(1.e-9).log()).sum(-1)
    motion = (p-prev).abs().sum(-1)
    h = (state.z_H[:,-81:].float()-old.z_H[:,-81:].float()).square().mean(-1).sqrt()
    l = (state.z_L[:,-81:].float()-old.z_L[:,-81:].float()).square().mean(-1).sqrt()
    pivot = gap.masked_fill(~mask,torch.inf).argmin(1)
    row = torch.arange(len(x),device=x.device)
    vals = [*summary(top[...,0]),*summary(gap),*summary(entropy),*summary(motion),
            *summary(h),*summary(l),avg((p.argmax(-1)!=prev.argmax(-1)).float()),
            avg((gap<.1).float()),avg((gap>.9).float()),blank.mean(-1),model.q_logit(state),
            top[row,pivot,0],motion[row,pivot],h[row,pivot],l[row,pivot],torch.full_like(h[:,0],depth/30)]
    return torch.stack(vals,1)


def trial_input(x,p,kind):
    top,digit = p.sort(dim=-1,descending=True,stable=True)
    gap = (top[...,0]-top[...,1]).masked_fill(x!=1,torch.inf)
    sites = gap.argsort(dim=1,stable=True)
    pivot = sites[:,1 if kind==2 else 0]
    rows = torch.arange(len(x),device=x.device)
    if kind<3:
        symbol = digit[rows,pivot,int(kind==1)]+2
    else:
        # Fixed pair determined only by a location hash, independent of digit probabilities.
        symbol = (5*pivot+3+4*(kind-3))%9+2
    temp = x.clone()
    temp[rows,pivot] = symbol.to(x.dtype)
    return temp


def trial(model,state,b,p,kind):
    x = b["inputs"]
    proposal = x if kind<0 else trial_input(x,p,kind)
    child,_ = model.step(state,dict(b,inputs=proposal))
    released,z = model.step(child,b)
    return released,z


def prefix(model,x):
    b = batch_for(x,"cuda")
    s = model.initial(b)
    for i in range(6):
        s,z = model.step(s,b)
        if i==3:
            old,q = s,probability(z)
    p,c,g = observe(z,b["inputs"])
    return b,old,q,s,p,c,g,ready(p,q,b["inputs"])


@torch.no_grad()
def collect(model,x,y,extra):
    b,old,prev,state,p,c,g,exit6 = prefix(model,x)
    inputs = b["inputs"]
    cs,guesses,features,pc,pg = [c],[g],[],[],[]
    for t in DEPTHS:
        features.append(infos(model,state,old,p,prev,inputs,t))
        pairs = []
        for k in range(5 if extra else 2):
            _,z = trial(model,state,b,p,k)
            pairs.append(observe(z,inputs)[1:])
        pc.append(torch.stack([v[0] for v in pairs],1))
        pg.append(torch.stack([v[1] for v in pairs],1))
        if t==6:
            placebo,ref = trial(model,state,b,p,-1)
        for step in range(1,5):
            state,z = model.step(state,b)
            p,c,g = observe(z,inputs)
            cs.append(c)
            guesses.append(g)
            if step==2:
                old,prev = state,p
                if t==6:
                    if not (torch.equal(placebo.z_H,state.z_H) and torch.equal(placebo.z_L,state.z_L)
                            and torch.equal(ref,z)):
                        raise ValueError("Shadow parity failed")
    # Scoring only. Neither the student nor any action rule receives these grids.
    truth = torch.as_tensor(y,device="cuda")
    return dict(exit=exit6, features=torch.stack(features,1),
                c=torch.stack(cs,1),pc=torch.stack(pc,1),
                counts=(torch.stack(guesses,1)==truth[:,None]).sum(-1).byte(),
                pcounts=(torch.stack(pg,1)==truth[:,None,None]).sum(-1).byte())


def extract(model,x,y,width,extra):
    assert len(x)%width==0
    pieces = []
    for i in range(0,len(x),width):
        part = slice(i,i+width)
        pieces.append(collect(model,x[part],y[part],extra))
        if (i+width)%512==0:
            print("parents",i+width,"width",width,flush=True)
    out = {k:torch.cat([r[k] for r in pieces]).cpu().numpy() for k in pieces[0]}
    assert all(np.isfinite(v).all() for v in out.values())
    return out


def metadata(args):
    return dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),sources={
        f:sha256(HERE/f) for f in ("roll.py","PROTOCOL.md","cohort.json")},
        data=sha256(args.data),weights=sha256(args.weights),config=sha256(args.config),fresh=sha256(args.fresh))


def main():
    args = parse()
    model,base = setup(args)
    start = perf_counter()
    meta = metadata(args)
    assert args.mode=="bank"
    for split in ("cal","train"):
        x,y = base[split+"_x"],base[split+"_y"]
        record = extract(model,x,y,N,False)
        file = args.out/(split+".npz")
        np.savez_compressed(file,**record)
        meta[split] = dict(n=len(x),active=int((~record["exit"]).sum()),sha=sha256(file))
    meta.update(seconds=perf_counter()-start,peak=torch.cuda.max_memory_allocated())
    atomic(args.out/"bank.json",meta)
    print("bank ready",meta,flush=True)


if __name__=="__main__":
    main()
