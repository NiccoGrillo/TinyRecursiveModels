"""One-policy equivalent of live_pairing.execute.solve, retaining the final parent."""
import numpy as np
import torch

from experiments.adaptive_depth.live import put
from experiments.adaptive_depth.schedule import choose_pool
from experiments.live_pairing.choice import ordinary, choose, edit
from experiments.live_pairing.execute import start, dispatch, WIDTH
from .model import observations, link, grids


def live(model,x,at_fork=False):
    b,s,p,c,g,stopped = start(model,x)
    n = len(x)
    calls = 6*n//WIDTH
    work = np.full(n,6,np.int16)
    remaining = np.full(n//WIDTH,640,int)
    active = ~stopped.cpu().numpy()
    best,grid = c.clone(),g.clone()
    p6,p8 = p.clone(),torch.zeros_like(p)
    previous = torch.zeros(n,2,81,9,device=p.device)
    pivot = torch.zeros(n,dtype=torch.long,device=p.device)
    fork = {}

    def save(value,answer):
        use = value>best[rows]
        best[rows] = torch.where(use,value,best[rows])
        grid[rows] = torch.where(use[:,None],answer,grid[rows])

    for purchase in range(30):
        mask = choose_pool(active,c.cpu().numpy(),remaining,4)
        ids = np.flatnonzero(mask)
        if not len(ids):
            break
        rows = torch.as_tensor(ids,device=p.device)
        if purchase%2==0:
            tokens = b["inputs"][rows]
            if purchase==2:
                history = torch.cat((torch.stack((p6[rows],p8[rows],p[rows]),1),previous[rows]),1)
                sites,digits,act = choose(tokens,p[rows],history,pivot[rows],("current",),{})
                repl = edit(tokens,sites,digits,act[0])
                fork = dict(rows=ids,history=history,prior_grid=grid[rows][None])
                if at_fork:
                    return b,s,rows,history,best[rows],grid[rows],repl
            else:
                repl,loc = ordinary(tokens,p[rows],None)
                if purchase==0:
                    pivot[rows] = loc
            _,child,value,answer,count = dispatch(model,b,s,rows.repeat_interleave(2),repl.flatten(0,1))
            calls += count
            for i in range(2):
                save(value[i::2],answer[i::2])
            if purchase==0:
                previous[rows] = child.reshape(len(ids),2,81,9)
            if purchase==2:
                fork["post_grid"] = grid[rows][None]
        else:
            for i in range(4):
                state,now,value,answer,count = dispatch(model,b,s,rows)
                put(s,rows,state)
                calls += count
                save(value,answer)
                if purchase==1 and i==1:
                    p8[rows] = now
            p[rows],c[rows] = now,value
        work[mask] += 4
        active = mask & (best.cpu().numpy()<.98) & (work<126)
    assert np.all(work.reshape(-1,WIDTH).sum(1)+remaining==1024)
    assert np.array_equal(fork["rows"],np.flatnonzero(work>=18))
    return dict(grid=grid[None].cpu().numpy(),work=work[None],calls=calls,best=best[None],
                stop=best[None]>=.98,fork=fork,b=b,state=s,parent=p)


def parity(a,b):
    for k in ("grid","work"):
        assert np.array_equal(a[k],b[k]),k
    assert a["calls"]==b["calls"] and torch.equal(a["best"],b["best"])
    assert np.array_equal(a["fork"]["rows"],b["fork"]["rows"])
    for k in ("history","prior_grid","post_grid"):
        assert torch.equal(a["fork"][k],b["fork"][k]),k


def survivors(q):
    ids = q["fork"]["rows"]
    keep = ~q["stop"][0,ids].cpu().numpy()
    return ids[keep],np.flatnonzero(keep)


def continuation(model,q,scheduled=False):
    """Four extra row-steps. Parent copies permit repeated independent timings."""
    idx,_ = survivors(q)
    b,s = q["b"],q["state"]
    rows = torch.as_tensor(idx,device="cuda")
    work = q["work"][0,idx]
    pair = ((work-14)%8==0)&scheduled
    scores = q["best"][0,rows].clone()
    grid = torch.as_tensor(q["grid"][0,idx],device="cuda")
    calls = 0

    def save(loc,v,g):
        take = v>scores[loc]
        grid[loc] = torch.where(take[:,None],g,grid[loc])
        scores[loc] = torch.where(take,v,scores[loc])

    if pair.any():
        r = rows[pair]
        repl,_ = ordinary(b["inputs"][r],q["parent"][r],None)
        _,_,v,g,k = dispatch(model,b,s,r.repeat_interleave(2),repl.flatten(0,1))
        calls += k
        for i in range(2):
            save(pair,v[i::2],g[i::2])
    if (~pair).any():
        r = rows[~pair]
        # Only the selected rows advance. No extra funding or reallocation.
        carry = s
        arg = b
        for i in range(4):
            carry,_,v,g,k = dispatch(model,arg,carry,r)
            calls += k
            save(~pair,v,g)
            if i==0:
                arg = {key:z[r] for key,z in b.items()}
                r = torch.arange(len(r),device=r.device)
    output = q["grid"][0].copy()
    output[idx] = grid.cpu().numpy()
    return output,calls


def predict(net,x,hist,arm,route=None):
    """Physical batch 64 even when solving one late survivor."""
    both,solo = [],[]
    for start_at in range(0,len(x),WIDTH):
        z,r = x[start_at:start_at+WIDTH],hist[start_at:start_at+WIDTH]
        n = len(z)
        if n<WIDTH:
            z = torch.cat((z,z[:1].expand(WIDTH-n,-1)))
            r = torch.cat((r,r[:1].expand(WIDTH-n,-1,-1,-1)))
        scores,private = net(observations(z,r,arm),route or link(arm))
        both.append(scores[:n])
        solo.append(private[:n,-1])
    return torch.cat(both),torch.cat(solo)


def repair(net,q,arm):
    idx,local = survivors(q)
    grid = q["grid"][0].copy()
    if len(idx):
        x = q["b"]["inputs"][idx]
        z,_ = predict(net,x,q["fork"]["history"][local],arm)
        grid[idx] = grids(z[:,-1],x).cpu().numpy()
    return grid,(len(idx)+WIDTH-1)//WIDTH
