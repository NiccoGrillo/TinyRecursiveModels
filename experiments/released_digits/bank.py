"""Generate paid next-action tables from protected, frozen parent histories on GH200."""
from itertools import combinations
from time import perf_counter
import json
import os

import numpy as np
import torch

from experiments.adaptive_depth.replicate import arguments
from experiments.adaptive_depth.roll import prefix,observe
from experiments.adaptive_depth.live import take
from experiments.adaptive_depth.schedule import choose_pool
from experiments.clocked_trials.trial import shortlist
from experiments.anchor_revision.trm_data import setup
from experiments.decision_stability.model import sha256
from .audit import HERE,B,data

PAIRS = list(combinations(range(4),2))
FLOOR = .98
FILES = ("bank.py","bank.slurm","audit.py","cohort.json","DESIGN.md")


def menu(x,sites,digits):
    """Four one-site pairs then two possible associations at each pair of sites."""
    n = len(x)
    seq = x[:,None,None].expand(-1,16,2,-1).clone()
    row = torch.arange(n,device=x.device)
    for i in range(4):
        seq[row,i,:,sites[:,i]] = digits[:,i].to(x.dtype)+2
    for j,(i,k) in enumerate(PAIRS):
        for swap in range(2):
            a = 4+2*j+swap
            seq[row,a,:,sites[:,i]] = digits[:,i].to(x.dtype)+2
            seq[row,a,:,sites[:,k]] = (digits[:,k].flip(1) if swap else digits[:,k]).to(x.dtype)+2
    return seq


def releases(model,s,b,rows,changes):
    """One conditional macro, one released macro. Fix physical width even in the final group."""
    need = len(rows)
    pad = (-need)%B
    if pad:
        rows = torch.cat((rows,rows[:1].expand(pad)))
        changes = torch.cat((changes,changes[:1].expand(pad,-1)))
    outputs = []
    for q in range(0,len(rows),B):
        r = rows[q:q+B]
        part = {k:v[r] for k,v in b.items()}
        mid,_ = model.step(take(s,r),dict(part,inputs=changes[q:q+B]))
        _,z = model.step(mid,part)
        outputs.append(observe(z,part["inputs"]))
    return tuple(torch.cat(v)[:need] for v in zip(*outputs))


def generate(model,x,train):
    b,_,_,s,p,c,g,exit6 = prefix(model,x)
    inp = b["inputs"]
    row = torch.arange(B,device=inp.device)
    active = ~exit6.cpu().numpy()
    money = np.array([640])
    best = c.clone()
    timeline = [(c[:,None],g[:,None])]
    choices = []
    visits = 0
    # Stage 0 is common. From each funded decision evaluate up to two further
    # standard pairs with four ordinary updates between successive pairs.
    last = 3 if train else 1
    for stage in range(last+3):
        sites,order = shortlist(inp,p)
        digits = order[row[:,None],sites,:2]
        pivot = sites[:,0]
        trial = inp[:,None].expand(-1,2,-1).clone()
        trial[row,:,pivot] = digits[:,0].to(inp.dtype)+2
        released,value,candidate = releases(model,s,b,row.repeat_interleave(2),trial.flatten(0,1))
        value,candidate = value.view(B,2),candidate.view(B,2,81)
        released = released.view(B,2,81,9)
        visits += 2
        if stage<=last:
            funded = choose_pool(active,c.cpu().numpy(),money,4)
            if stage and funded.any():
                r = torch.as_tensor(np.flatnonzero(funded),device=inp.device)
                n = len(r)
                seq = menu(inp[r],sites[r],digits[r])
                assert torch.equal(trial[r],seq[:,0])
                # All sixteen actions are measured at the same width, including
                # action zero as a check on the original rollout's slot ordering.
                _,a,g = releases(model,s,b,r.repeat_interleave(32),seq.flatten(0,2))
                a,g = a.view(n,16,2),g.view(n,16,2,81)
                assert torch.equal(a[:,0],value[r]) and torch.equal(g[:,0],candidate[r])
                visits += (n*32+B-1)//B
                history = torch.stack((old,middle,p,previous[:,0],previous[:,1]),dim=1)
                choices.append(dict(rows=r,stage=stage,input=inp[r],hist=history[r].half(),
                      sites=sites[r],symbols=digits[r],oldsite=oldsite[r],best=best[r],
                      score=a,grid=g,offset=len(timeline)))
            active = funded&(torch.maximum(best,value.amax(1)).cpu().numpy()<FLOOR)
            best = torch.maximum(best,value.amax(1))
        timeline.append((value,candidate))
        if stage==last+2:
            break
        if stage<last:
            go = choose_pool(active,c.cpu().numpy(),money,4)
        old,previous,oldsite = p,released,pivot
        scores,grids = [],[]
        for u in range(4):
            s,z = model.step(s,b)
            p,c,g = observe(z,inp)
            if u==1:
                middle = p
            scores.append(c)
            grids.append(g)
        scores = torch.stack(scores,1)
        timeline.append((scores,torch.stack(grids,1)))
        if stage<last:
            best = torch.maximum(best,scores.amax(1))
            active = go&(best.cpu().numpy()<FLOOR)
    return timeline,choices,6+4*(last+2)+visits*2


def counterfactual(best,correct,score,exact,future):
    """Reader and stopping on all actions. Returns are exact after 4/12/20 row-steps."""
    best = best[:,None].expand(-1,16)
    correct = correct[:,None].expand(-1,16)
    out = []
    for j,(a,h) in enumerate([(score,exact),*future]):
        if j:
            a,h = a[:,None,:].expand(-1,16,-1),h[:,None,:].expand(-1,16,-1)
        # An action which has already been funded completes in full.
        active = (best<FLOOR) if j else torch.ones_like(best,dtype=torch.bool)
        for k in range(a.shape[-1]):
            take_it = active&(a[:,:,k]>best)
            correct = torch.where(take_it,h[:,:,k],correct)
            best = torch.where(take_it,a[:,:,k],best)
        if j%2==0:
            out.append(correct)
    return torch.stack(out,2)


def labels(timeline,choices,y,first):
    target = torch.as_tensor(y,device=timeline[0][0].device)
    flags = [(s,(g==target[:,None]).all(-1)) for s,g in timeline]
    for v in choices:
        r = v["rows"]
        t = v["offset"]
        before = torch.cat([h[r] for _,h in flags[:t]],1)
        values = torch.cat([s[r] for s,_ in flags[:t]],1)
        assert torch.equal(values.amax(1),v["best"])
        initial = before.gather(1,values.argmax(1,keepdim=True))[:,0]
        exact = (v["grid"]==target[r,None,None,:]).all(-1)
        future = [(s[r],h[r]) for s,h in flags[t+1:t+5]]
        outcome = counterfactual(v["best"],initial,v["score"],exact,future)
        assert outcome.shape==(len(r),16,3)
        truth = target[r].gather(1,v["sites"])-2
        assert (truth>=0).all() and (truth<9).all()
        yield dict(index=r+first,stage=torch.full_like(r,v["stage"]),blank=v["input"]==1,
                   hist=v["hist"],sites=v["sites"],symbols=v["symbols"],oldsite=v["oldsite"],
                   best=v["best"],prior=before.any(1),covered=exact.any(2),outcome=outcome,
                   truth=truth,answer=target[r]-2)


@torch.inference_mode()
def build(model,x,y,first,train):
    buffer = []
    paid = 0
    for i in range(0,len(x),B):
        timeline,choices,cost = generate(model,x[i:i+B],train)
        buffer.extend(labels(timeline,choices,y[i:i+B],first+i))
        paid += cost*B
        if (i+B)%2048==0:
            print("parents",i+B,"macros",paid,flush=True)
    return {k:torch.cat([v[k] for v in buffer]).cpu().numpy() for k in buffer[0]},paid


@torch.inference_mode()
def main():
    a = arguments()
    model,base = setup(a)
    assert sha256(a.config)=="811e64a1fa2e923e601791339b736bb3bab8bd350778ba116908d7965c021777"
    holdout = os.environ.get("NINE_TEST")=="1"
    start = perf_counter()
    meta = dict(shard=a.mode,parts={},sources={k:sha256(HERE/k) for k in FILES},
            checkpoint=sha256(a.weights),torch=str(torch.__version__),device=torch.cuda.get_device_name())
    for name in (("test",) if holdout else ("train","cal")):
        path = a.fresh.with_name(name+".npz")
        ids,x,y = data(path,name)
        n = len(ids) if holdout else len(ids)//4
        first = 0 if holdout else n*a.mode
        out,charged = build(model,x[first:first+n],y[first:first+n],first,name=="train")
        file = a.out/(name+".npz")
        np.savez(file,**out)
        meta["parts"][name] = dict(first=first,n=n,stages=np.bincount(out["stage"]).tolist(),
             paid=charged,sha=sha256(file),source=sha256(path))
        print("verified",name,meta["parts"][name],flush=True)
    meta.update(seconds=perf_counter()-start,peak_cuda=torch.cuda.max_memory_allocated())
    (a.out/"bank.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
