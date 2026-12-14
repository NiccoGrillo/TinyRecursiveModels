"""Private trials, with an optional one-vector message to the next site choice."""
import numpy as np
import torch

from experiments.adaptive_depth.roll import N,prefix,observe
from experiments.adaptive_depth.schedule import choose_pool
from experiments.adaptive_depth.live import take,put
from experiments.decision_stability.model import State

WORK = ("serial","pair","single","avoid","response","motion","shuffle")
TIME = ("stream","packed","dense","packed_response")


def shortlist(x,p,exclude=None):
    value,digit = p.sort(dim=2,descending=True,stable=True)
    mask = x!=1
    if exclude is not None:
        mask.scatter_(1,exclude[:,None],True)
    gap = (value[...,0]-value[...,1]).masked_fill(mask,torch.inf)
    sites = gap.argsort(dim=1,stable=True)[:,:4]
    return sites,digit


def difference(a,b):
    return .5*(a-b).abs().sum(2)


def choice(sites,score):
    return score.gather(1,sites).argmax(1)


def hypotheses(x,p,previous,signal,arm,index,rng,rank_override=None):
    """Only observations available at the current decision. No candidate readouts."""
    avoid = arm in ("response","motion","shuffle","avoid","packed_response")
    sites,digit = shortlist(x,p,previous if avoid else None)
    rows = torch.arange(len(x),device=x.device)
    ranks = torch.zeros_like(rows)
    if rank_override is not None:
        ranks.fill_(rank_override)
    elif previous is not None and arm in ("response","shuffle","motion","packed_response"):
        ranks = choice(sites,signal)
        if arm=="shuffle":
            ranks = ranks[torch.as_tensor(rng.permutation(len(x)),device=x.device)]
    pivot = sites[rows,ranks]
    lanes = (index%2,) if arm in ("single","dense") else (0,1)
    inp = x[:,None].expand(-1,len(lanes),-1).clone()
    for j,k in enumerate(lanes):
        inp[rows,j,pivot] = (2+digit[rows,pivot,k]).to(x.dtype)
    return inp,pivot,ranks


def update(grid,best,ids,out,value):
    take_it = value>best[ids]
    grid[ids] = torch.where(take_it[:,None],out,grid[ids])
    best[ids] = torch.maximum(best[ids],value)


@torch.inference_mode()
def run(model,x,arm,pool,log):
    """Work schedules actually compact. Clock schedules speculate the first two
    main steps concurrently with the two-step private trajectories."""
    assert arm in WORK+TIME
    timed = arm in TIME
    plain = arm in ("stream","serial")
    one = arm in ("single","dense")
    rng = np.random.default_rng(140013+pool)
    b,_,_,s,p,c,grid,exit6 = prefix(model,x)
    active = ~exit6.cpu().numpy()
    best = c.clone()
    depth = np.full(N,6,int)
    work = depth.copy()
    calls = 6
    elapsed = log.publish(grid,work,calls)
    remaining = np.array([640])
    saved = torch.zeros_like(b["inputs"],dtype=torch.float32)
    previous = torch.zeros((N,),device="cuda",dtype=torch.long)
    rank_hist = torch.zeros(4,device="cuda",dtype=torch.long)
    attempts = 0

    def buy(cost):
        if timed:
            return np.flatnonzero(active)
        return np.flatnonzero(choose_pool(active,c.cpu().numpy(),remaining,cost))

    def publish(ids,spent,advance,nb):
        nonlocal calls,elapsed
        work[ids] += spent
        depth[ids] += advance
        calls += nb
        elapsed = log.publish(grid,work,calls)
        active[ids] = (best.cpu().numpy()[ids]<.98)&(
            (depth[ids]<272) if timed else (work[ids]<126))

    for j in range(266):
        if not active.any() or (timed and elapsed>2000):
            break
        if not plain:
            width = 1 if one else 2
            ids = buy(2*width)
            if not len(ids):
                break
            rows = torch.as_tensor(ids,device="cuda")
            altered,pivot,rank = hypotheses(b["inputs"][rows],p[rows],previous[rows] if j else None,
                                            saved[rows],arm,j,rng)
            previous[rows] = pivot
            if j:
                rank_hist.scatter_add_(0,rank,torch.ones_like(rank))
            attempts += len(ids)
            copies = rows.repeat_interleave(width)
            # Speculative variants advance the actual parent in the final segment.
            physical = torch.cat((copies,rows)) if timed else copies
            part = {k:v[physical] for k,v in b.items()}
            temp = altered.flatten(0,1)
            if timed:
                temp = torch.cat((temp,b["inputs"][rows]))
            mid,logit = model.step(take(s,physical),dict(part,inputs=temp))
            new,z = model.step(mid,part)
            size = len(copies)
            child,conf,candidate = observe(z[:size],part["inputs"][:size])
            block = child.view(len(ids),width,81,9)
            if width==2:
                saved[rows] = difference(block[:,0],block[:,1])
            for lane in range(width):
                update(grid,best,rows,candidate[lane::width],conf[lane::width])
            if timed:
                for zz in (logit[size:],z[size:]):
                    now,score,out = observe(zz,b["inputs"][rows])
                    update(grid,best,rows,out,score)
                put(s,rows,State(new.z_H[size:],new.z_L[size:]))
                p[rows],c[rows] = now,score
            publish(ids,2*(width+int(timed)),2*int(timed),2)
            if timed and (elapsed>2000 or one):
                continue
        if not active.any():
            break
        quantum = 1 if plain else (2 if one or timed else 4)
        ids = buy(quantum)
        if not len(ids):
            break
        rows = torch.as_tensor(ids,device="cuda")
        part = {k:v[rows] for k,v in b.items()}
        state = take(s,rows)
        for k in range(quantum):
            state,z = model.step(state,part)
            now,value,out = observe(z,part["inputs"])
            update(grid,best,rows,out,value)
            if arm=="motion" and k==1:
                prior = now
        if arm=="motion":
            saved[rows] = difference(now,prior)
        put(s,rows,state)
        p[rows],c[rows] = now,value
        publish(ids,quantum,quantum,quantum)
    if not timed:
        assert work.max()<=126 and work.sum()+remaining.item()==1024
    log.info.update(attempts=attempts,rank=rank_hist.cpu().tolist(),exit6=int(exit6.sum()),
                    depth=depth.tolist(),charged=int(work.sum()))
