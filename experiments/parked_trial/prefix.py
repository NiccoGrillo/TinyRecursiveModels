"""Step-ten prefix from consequence_reader with optional pool rebalancing."""
from .balance import order
import numpy as np
import torch

from experiments.adaptive_depth.live import put
from experiments.adaptive_depth.schedule import choose_pool
from experiments.live_pairing.execute import dispatch, WIDTH
from experiments.recurrent_repair.replicate import begin
from experiments.recurrent_repair.tail import predict
from experiments.recurrent_repair.proposals import propose


def prior(nets,tokens,p,seed=17):
    # The parent reader ignores the two trial slots. Deliberately do not supply them.
    h = torch.cat((p,p[:,:2]),1)
    z,_ = predict(nets["parent",seed],tokens,h,"parent")
    return z[:,-1]


def prefix(model,x,nets,serial=False,balanced=False):
    """Stop immediately before spending the four reserved steps at depth ten.

    In serial mode A executes first, and rows passing the usual archive
    threshold leave immediately. All remaining rows have both attempts.
    """
    n = len(x)
    b,s,p6,c,g,stopped,p2,p4 = begin(model,x)
    perm = order(stopped,c) if balanced else np.arange(n)
    inverse = np.argsort(perm)
    calls = 6*n//WIDTH
    work = np.full(n,6,np.int16)
    remaining = np.full(n//WIDTH,640,int)
    best,grid = c.clone(),g.clone()

    def save(rows,value,candidate):
        use = value>best[rows]
        best[rows] = torch.where(use,value,best[rows])
        grid[rows] = torch.where(use[:,None],candidate,grid[rows])

    def fund(active,score,cost):
        mask = choose_pool(active[perm],score.cpu().numpy()[perm],remaining,cost)[inverse]
        work[mask] += cost
        return torch.as_tensor(np.flatnonzero(mask),device=p6.device),mask

    active = ~stopped.cpu().numpy()
    rows,mask = fund(active,c,2 if serial else 4)
    assert np.array_equal(mask,active)
    n6 = len(rows)
    tokens = b["inputs"][rows]
    z6 = prior(nets,tokens,torch.stack((p2[rows],p4[rows],p6[rows]),1))
    q6 = z6.softmax(-1)
    pair = propose(tokens,p6[rows],q6,"shift-4")
    if serial:
        _,a,va,ga,k = dispatch(model,b,s,rows,pair[:,0])
        calls += k
        save(rows,va,ga)
        keep = mask & (best.cpu().numpy()<.98)
        targets,mask = fund(keep,c,2)
        assert np.array_equal(mask,keep)
        loc = torch.searchsorted(rows,targets)
        _,d,vd,gd,k = dispatch(model,b,s,targets,pair[loc,1])
        calls += k
        save(targets,vd,gd)
        released = torch.stack((a[loc],d),1)
        raw = torch.stack((ga[loc],gd),1)
        rows,pair,q6 = targets,pair[loc],q6[loc]
    else:
        _,r,v,candidate,k = dispatch(model,b,s,rows.repeat_interleave(2),pair.reshape(-1,81))
        calls += k
        released = r.reshape(-1,2,81,9)
        raw = candidate.reshape(-1,2,81)
        for i in range(2):
            save(rows,v[i::2],raw[:,i])
    n_b = len(rows)
    # The only state writes are the four ordinary macros on original inputs.
    running = mask & (best.cpu().numpy()<.98)
    advance,mask = fund(running,c,4)
    p10 = p6.clone()
    p8 = torch.zeros_like(p6)
    for t in range(7,11):
        state,now,value,answer,k = dispatch(model,b,s,advance)
        calls += k
        put(s,advance,state)
        save(advance,value,answer)
        if t==8:
            p8[advance] = now
    p10[advance],c[advance] = now,value
    running = mask & (best.cpu().numpy()<.98)
    at,mask = fund(running,c,4)
    assert len(at)>0 and (work[mask]==18).all()
    ix = torch.searchsorted(rows,at)
    h = torch.stack((p6[at],p8[at],p10[at]),1)
    x10 = b["inputs"][at]
    z = prior(nets,x10,h)
    paid = ((n6+WIDTH-1)//WIDTH+(len(at)+WIDTH-1)//WIDTH)*WIDTH
    return dict(perm=perm,inverse=inverse,b=b,s=s,p=p10,c=c,best=best,grid=grid,work=work,remaining=remaining,
                calls=calls,reads=n6+len(at),padded_reads=paid,first=n6,second=n_b,
                at=at,ids=np.flatnonzero(mask),raw=raw[ix],prior=grid[at],
                obs=dict(x=x10,h=h,q=q6[ix],z=z,edit=pair[ix],r=released[ix]))
