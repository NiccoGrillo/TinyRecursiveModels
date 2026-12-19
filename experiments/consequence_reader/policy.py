"""Run a complete active-budget search with a learned second intervention.

A single policy gets its own full execution. A collection shares exactly the
same protected parent, with separate funding, retirement and output selection.
"""
import torch
import numpy as np

from experiments.adaptive_depth.live import put
from experiments.live_pairing.choice import ordinary
from experiments.live_pairing.execute import dispatch, allocate, WIDTH
from experiments.recurrent_repair.proposals import propose, digit_mass
from .prefix import prefix, prior
from .model import features, masks, ARMS
from .train import bits, SEEDS

LEARNED = (*ARMS,"crossed")
FIXED = ("frozen","avoid","rotate")
ALL = (*FIXED,*(f"{arm}-{s}" for arm in LEARNED for s in SEEDS))
SERIAL = "serial"


def no_repeat(x,edit,p):
    _,m,_ = masks(x,edit)
    return digit_mass(p.masked_fill(m.bool().any(1),0))


def score(net,obs,kind,random):
    """Fixed 64-wide proposals. Never read a target or a saved archive."""
    raw = features(obs,kind,random)
    n = len(raw)
    pad = (-n)%WIDTH
    idx = torch.arange(n+pad,device=raw.device).clamp_max(n-1)
    parts = [net(raw[sl],obs["z"][sl],kind=="late")[0][:,-1] for sl in idx.split(WIDTH)]
    return torch.cat(parts)[:n]


def guesses(obs,nets,readers,names,random):
    x,h,z = obs["x"],obs["h"],obs["z"]
    p = h[:,2]
    base = z.softmax(-1)
    def pair(q):
        return propose(x,p,q,"shift-4")
    frozen = pair(base)
    trials = []
    logits = []
    for name in names:
        if name in ("frozen",SERIAL):
            a,out = frozen,z
        elif name=="rotate":
            q = prior(nets,x,h,47).softmax(-1)
            a = torch.stack((frozen[:,0],pair(q)[:,1]),1)
            out = z
        elif name=="avoid":
            q = no_repeat(x,obs["edit"],base)
            a,out = pair(q),z
        else:
            kind,seed = name.split("-")
            source = "paired" if kind=="crossed" else kind
            out = score(readers[source,int(seed)],obs,kind,random)
            a = pair(out.softmax(-1))
        trials.append(a)
        logits.append(out)
    return torch.stack(trials),torch.stack(logits)


def solve(model,x,nets,readers,names,wave):
    serial = names==(SERIAL,)
    assert serial or set(names)<=set(ALL)
    assert len(set(names))==len(names)>0
    q = prefix(model,x,nets,serial)
    obs,idx,ids = q["obs"],q["at"],q["ids"]
    random = bits(len(idx),19120+wave,idx.device) if any(k.startswith("unbound-") for k in names) else None
    trial,logits = guesses(obs,nets,readers,names,random)
    w,n = len(names),len(x)
    best = q["best"][None].expand(w,-1).clone()
    grid = q["grid"][None].expand(w,-1,-1).clone()
    work = np.broadcast_to(q["work"],(w,n)).copy()
    remain = np.broadcast_to(q["remaining"],(w,n//WIDTH)).copy()
    b,s,p,c = (q[k] for k in ("b","s","p","c"))

    def save(rows,eligible,conf,answer):
        use = eligible & (conf>best[:,rows])
        best[:,rows] = torch.where(use,conf,best[:,rows])
        grid[:,rows] = torch.where(use[:,:,None],answer,grid[:,rows])

    rows = idx.repeat_interleave(2).repeat(w)
    _,_,val,cand,k = dispatch(model,b,s,rows,trial.reshape(-1,81))
    calls = q["calls"]+k
    cand = cand.reshape(w,len(ids),2,81)
    val = val.reshape(w,len(ids),2)
    for i in range(2):
        save(idx,True,val[:,:,i],cand[:,:,i])
    post = grid[:,idx]
    active = np.zeros_like(work,dtype=bool)
    active[:,ids] = best[:,idx].cpu().numpy()<.98

    for purchase in range(3,30):
        funded = allocate(active,c.cpu().numpy(),remain,4)
        use = np.flatnonzero(funded.any(0))
        if not len(use):
            break
        rows = torch.as_tensor(use,device=p.device)
        eligible = torch.as_tensor(funded[:,use],device=p.device)
        if purchase%2:
            for _ in range(4):
                state,now,value,answer,k = dispatch(model,b,s,rows)
                calls += k
                put(s,rows,state)
                save(rows,eligible,value[None],answer[None])
            p[rows],c[rows] = now,value
        else:
            edits = ordinary(b["inputs"][rows],p[rows],None)[0]
            _,_,value,answer,k = dispatch(model,b,s,rows.repeat_interleave(2),edits.reshape(-1,81))
            calls += k
            for i in range(2):
                save(rows,eligible,value[i::2][None],answer[i::2][None])
        work[funded] += 4
        active = funded & (best.cpu().numpy()<.98) & (work<126)
    assert np.all(work.reshape(w,-1,64).sum(2)+remain==1024) and work.max()<=126
    assert np.array_equal(work>=18,np.broadcast_to(q["work"]>=18,work.shape))
    extra = len(ids) if names==("rotate",) else 0
    learned = len(ids) if w==1 and names[0] not in (*FIXED,SERIAL) else 0
    charges = dict(steps=calls*WIDTH,prior=q["reads"]+extra,
                   padded_prior=q["padded_reads"]+extra+(-extra)%WIDTH,
                   correction=learned,padded_correction=learned+(-learned)%WIDTH) if w==1 else None
    return dict(ids=ids,first=q["first"],second=q["second"],obs=obs,prior=q["prior"],
                raw=q["raw"],trial=trial,val=val,cand=cand,post=post,logits=logits,
                grid=grid.cpu().numpy(),best=best,work=work,charges=charges)


@torch.inference_mode()
def run_policy(model,x,nets,readers,name,wave=0):
    """One full 1,024-puzzle study wave. step-ten recipients must be present."""
    if x.shape!=(1024,81):
        raise ValueError("Expected 1,024 rows of 81 input tokens")
    q = solve(model,x,nets,readers,(name,),wave)
    return dict(grid=q["grid"][0],confidence=q["best"][0].cpu().numpy(),work=q["work"][0],
                charges=q["charges"])
