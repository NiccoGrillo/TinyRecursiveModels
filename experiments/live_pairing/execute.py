"""Online allocation with a fixed-width TRM. No labels enter this module."""
import numpy as np
import torch

from experiments.adaptive_depth.roll import prefix,observe
from experiments.adaptive_depth.live import take,put
from experiments.adaptive_depth.schedule import choose_pool
from experiments.decision_stability.model import State
from .choice import ordinary, choose, edit

WIDTH = 64
SIZE = 16*WIDTH


def merge(states):
    return State(*(torch.cat([getattr(s,k) for s in states]) for k in ("z_H","z_L")))


def start(model,x):
    pieces = [prefix(model,t) for t in np.split(x,len(x)//WIDTH)]
    b = {k:torch.cat([p[0][k] for p in pieces]) for k in pieces[0][0]}
    return b,merge([p[3] for p in pieces]),*(torch.cat([p[k] for p in pieces]) for k in range(4,8))


def dispatch(model,b,state,rows,replacement=None):
    """Same physical width for every recurrence, including the final chunk."""
    chunks = []
    for r in range(0,len(rows),WIDTH):
        ids = rows[r:r+WIDTH]
        n = len(ids)
        if n<WIDTH:
            ids = torch.cat((ids,ids[:1].expand(WIDTH-n)))
        arg = {k:v[ids] for k,v in b.items()}
        s = take(state,ids)
        if replacement is not None:
            tmp = replacement[r:r+WIDTH]
            if n<WIDTH:
                tmp = torch.cat((tmp,tmp[:1].expand(WIDTH-n,-1)))
            s,_ = model.step(s,dict(arg,inputs=tmp))
        after,z = model.step(s,arg)
        p,c,g = observe(z,arg["inputs"])
        chunks.append((take(after,slice(0,n)),p[:n],c[:n],g[:n]))
    return (merge([q[0] for q in chunks]),*(torch.cat([q[k] for q in chunks]) for k in (1,2,3)),
            len(chunks)*(2 if replacement is not None else 1))


def allocate(active,priority,remaining,quantum,baseline=None):
    """Every policy has independent pools. The diagnostic cap replays purchases."""
    assert active.ndim==2 and active.shape[1]%WIDTH==0
    funded = choose_pool(active.ravel(),np.broadcast_to(priority,active.shape).ravel(),
                         remaining.ravel(),quantum).reshape(active.shape)
    if baseline is not None:
        for i,j in baseline:
            remaining[i] += quantum*funded[i].reshape(-1,WIDTH).sum(1)
            funded[i] = funded[j]&active[i]
            remaining[i] -= quantum*funded[i].reshape(-1,WIDTH).sum(1)
    assert remaining.min()>=0
    return funded


@torch.inference_mode()
def solve(model,x,arms,nets):
    single = arms==("single",)
    assert single or "single" not in arms
    w,n = len(arms),len(x)
    device = "cuda"
    b,s,p,c,g,stopped = start(model,x)
    calls = 6*n//WIDTH
    groups = n//WIDTH
    work = np.full((w,n),6,dtype=np.int16)
    depth = work.copy()
    remaining = np.full((w,groups),640,dtype=int)
    active = np.broadcast_to(~stopped.cpu().numpy(),(w,n)).copy()
    caps = [(i,arms.index("repeat")) for i,v in enumerate(arms) if v.startswith("capped-")]
    best = c[None].expand(w,-1).clone()
    grid = g[None].expand(w,-1,-1).clone()
    source = torch.zeros((w,n),device=device,dtype=torch.int16)
    winner = torch.full_like(source,6)
    p6 = p.clone()
    p8 = torch.zeros_like(p)
    pivot = torch.zeros(n,dtype=torch.long,device=device)
    previous = torch.zeros((n,2,81,9),device=device)
    answers = dict(rows=np.empty(0,dtype=int))
    lanes = 1 if single else 2
    quantum = 2*lanes
    reader_rows = 0

    def buy():
        mask = allocate(active,c.cpu().numpy(),remaining,quantum,caps)
        ids = np.flatnonzero(mask.any(0))
        return mask,ids,torch.as_tensor(ids,device=device)

    def save(mask,rows,value,candidate,step,origin):
        # mask, value, candidate start with a policy axis or a broadcast singleton.
        replace = mask&(value>best[:,rows])
        best[:,rows] = torch.where(replace,value,best[:,rows])
        grid[:,rows] = torch.where(replace[:,:,None],candidate,grid[:,rows])
        source[:,rows] = torch.where(replace,origin,source[:,rows])
        winner[:,rows] = torch.where(replace,step,winner[:,rows])

    def retire(mask):
        work[mask] += quantum
        return mask & (best.cpu().numpy()<.98) & (work<126)

    for turn in range(30):
        mask,ids,rows = buy()
        if len(ids)==0:
            break
        select = torch.as_tensor(mask[:,ids],device=device)
        inp = b["inputs"][rows]
        fork = turn==1 and not single
        if fork:
            assert mask[:,ids].all() and (depth[:,ids]==10).all() and (work[:,ids]==14).all()
            history = torch.cat((torch.stack((p6[rows],p8[rows],p[rows]),1),previous[rows]),1)
            sites,digits,a = choose(inp,p[rows],history,pivot[rows],arms,nets)
            reader_rows = 0 if arms==("repeat",) else len(ids)
            answers = dict(rows=ids,action=a,prior_grid=grid[:,rows].clone(),prior_best=best[:,rows].clone(),
                           history=history,sites=sites,digits=digits)
            repl = torch.stack([edit(inp,sites,digits,q) for q in a]).reshape(-1,81)
            copies = rows.repeat_interleave(2).repeat(w)
            variants = w
        else:
            change,loc = ordinary(inp,p[rows],turn%2 if single else None)
            if turn==0:
                pivot[rows] = loc
            repl = change.flatten(0,1)
            copies = rows.repeat_interleave(lanes)
            variants = 1
        _,child,confidence,candidate,count = dispatch(model,b,s,copies,repl)
        calls += count
        conf = confidence.reshape(variants,len(rows),lanes)
        cand = candidate.reshape(variants,len(rows),lanes,81)
        if turn==0 and not single:
            previous[rows] = child.reshape(len(rows),2,81,9)
        for k in range(lanes):
            save(select,rows,conf[:,:,k],cand[:,:,k],6+2*quantum*turn+quantum,k+1)
        if fork:
            answers.update(release=cand,post_grid=grid[:,rows].clone(),post_best=best[:,rows].clone())
        active = retire(mask)
        if not active.any():
            break
        mask,ids,rows = buy()
        if len(ids)==0:
            break
        select = torch.as_tensor(mask[:,ids],device=device)
        for k in range(quantum):
            state,now,value,out,count = dispatch(model,b,s,rows)
            calls += count
            put(s,rows,state)
            save(select,rows,value[None],out[None],6+2*quantum*turn+quantum+1+k,0)
            if turn==0 and k==1:
                p8[rows] = now
        p[rows],c[rows] = now,value
        depth[mask] += quantum
        active = retire(mask)
        if not active.any():
            break
    assert (work<=126).all()
    assert np.all(work.reshape(w,groups,WIDTH).sum(2)+remaining==1024)
    if caps:
        assert all((work[i]<=work[j]).all() for i,j in caps)
    return dict(grid=grid.cpu().numpy(),work=work,depth=depth,calls=calls,reader_rows=reader_rows,
                stop=best>=.98,source=source,winner=winner,best=best,fork=answers)
