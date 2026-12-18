"""Counterfactuals for two guided trials. Inputs are supplied clues and public emissions."""
import numpy as np
import torch

from experiments.adaptive_depth.live import put
from experiments.live_pairing.choice import ordinary, choose, edit
from experiments.live_pairing.execute import dispatch, allocate, WIDTH
from .replicate import begin
from .proposals import digit_mass, propose
from .tail import predict
from .snapshot import snapshot, ARMS

PLAIN = ("confident","smallgap","average","change","trend","sharp1.5","sharp2","sharp4")
PRIOR = ("map0.5","map1","map2","map4","map8")
LEARNED = ("double",*ARMS,"cache","single")


def simple(k,x,h,maps):
    """Two copies with exactly four common guesses and a two-way split."""
    p = h[:,2]
    base = digit_mass(p)
    if k=="smallgap":
        v,order = p.sort(dim=-1,descending=True,stable=True)
        gap = (v[...,0]-v[...,1]).masked_fill(x!=1,torch.inf)
        s = gap.argsort(dim=1,stable=True)[:,:5]
        common = x.scatter(1,s[:,:4],(order[...,0].gather(1,s[:,:4])+2).to(x.dtype))
        pair = common[:,None].expand(-1,2,-1).clone()
        r = torch.arange(len(x),device=x.device)
        pair[r,:,s[:,4]] = (order[r,s[:,4],:2]+2).to(x.dtype)
        return pair
    if k=="confident":
        q = base
    elif k in ("average","change"):
        q = digit_mass(h.mean(1))
    elif k=="trend":
        q = (2*base.clamp_min(1.e-7).log()-digit_mass(h[:,1]).clamp_min(1.e-7).log()).softmax(-1)
    elif k.startswith("sharp"):
        q = digit_mass(base.pow(float(k[5:])))
    elif k in PRIOR:
        symbols = torch.arange(2,11,device=x.device)
        filled = torch.where(x[:,:,None]==1,base,(x[:,:,None]==symbols).float())
        q = (base.clamp_min(1.e-7).log()+float(k[3:])*(maps[1]@filled)).softmax(-1)
    else:
        raise ValueError(k)
    return propose(x,p,q,"certain-4" if k in ("average","confident") else "shift-4")


def requests(names,x,h,rows,nets,first,cache,n):
    """All active policies see the same original state at this depth."""
    p = h[:,2]
    def make(k):
        if k=="current":
            if first:
                return ordinary(x,p,None)[0]
            idx = torch.zeros_like(x[:,0],dtype=torch.long)
            sites,digits,a = choose(x,p,h,idx,("current",),{})
            return edit(x,sites,digits,a[0])
        if k in (*PLAIN,*PRIOR):
            return simple(k,x,h,nets["parent",17].maps)
        arm,seed = k.split("-")
        seed = int(seed)
        assert arm in LEARNED
        if arm=="cache" and not first:
            # At every wave the original depth-six recipients contain the
            # union of all later recipients, even where an arm has retired.
            q = cache[seed][rows]
        else:
            if arm in ARMS:
                state = snapshot(p,arm)
                net = nets[arm,seed]
            else:
                state = torch.cat((h,h[:,:2]),1)
                net = nets["parent",seed]
            z,_ = predict(net,x,state,"parent")
            q = z[:,-1].softmax(-1)
            if first and arm=="double" and f"cache-{seed}" in names:
                cache[seed] = q.new_zeros((n,81,9))
                cache[seed][rows] = q
        return propose(x,p,q,"shift-4")

    choices,indices = {},[]
    for k in names:
        action = k.replace("single-","double-")
        if first:
            action = action.replace("cache-","double-")
        if action not in choices:
            choices[action] = make(action)
        indices.append(list(choices).index(action))
    return list(choices.values()),indices


def purchase_cost(names,t):
    return np.array([2 if t in (0,2) and k.startswith("single-") else 4
                     for k in names],np.int16)


def fund(active,score,remaining,cost,work):
    mask = np.empty_like(active)
    for charge in np.unique(cost):
        ix = np.flatnonzero(cost==charge)
        budget = remaining[ix].copy()
        mask[ix] = allocate(active[ix]&(work[ix]+charge<=126),score,budget,int(charge))
        remaining[ix] = budget
    return mask


def solve(model,x,nets,names):
    """Share only unchanged states. Standalone runs determine elapsed and padded work."""
    n,w = len(x),len(names)
    b,s,p,c,g,stopped,p2,p4 = begin(model,x)
    calls = 6*n//WIDTH
    work = np.full((w,n),6,np.int16)
    remaining = np.full((w,n//WIDTH),640,int)
    active = np.broadcast_to(~stopped.cpu().numpy(),(w,n)).copy()
    best = c[None].expand(w,-1).clone()
    grid = g[None].expand(w,-1,-1).clone()
    p6,p8 = p.clone(),torch.zeros_like(p)
    cache,info = {},{}
    aux = 0

    def save(value,answer,eligible):
        use = eligible & (value>best[:,rows])
        best[:,rows] = torch.where(use,value,best[:,rows])
        grid[:,rows] = torch.where(use[:,:,None],answer,grid[:,rows])

    for t in range(31):
        cost = purchase_cost(names,t)
        mask = fund(active,c.cpu().numpy(),remaining,cost,work)
        ids = np.flatnonzero(mask.any(0))
        if not len(ids):
            break
        rows = torch.as_tensor(ids,device=p.device)
        funded = torch.as_tensor(mask[:,ids],device=p.device)
        if t%2:
            for i in range(4):
                state,now,value,answer,k = dispatch(model,b,s,rows)
                put(s,rows,state)
                calls += k
                save(value[None],answer[None],funded)
                if t==1 and i==1:
                    p8[rows] = now
            p[rows],c[rows] = now,value
        else:
            tokens = b["inputs"][rows]
            if t<=2:
                stack = (p2,p4,p6) if t==0 else (p6,p8,p)
                h = torch.stack([u[rows] for u in stack],1)
                choices,ix = requests(names,tokens,h,rows,nets,t==0,cache,n)
                if w==1:
                    kind = names[0].split("-")[0]
                    if kind in LEARNED and (t==0 or kind!="cache"):
                        aux += (len(ids)+WIDTH-1)//WIDTH
            else:
                choices,ix = [ordinary(tokens,p[rows],None)[0]],[0]*w
            lanes = 1 if np.all(cost==2) else 2
            edits = torch.stack(choices)[:,:,:lanes]
            expanded = rows.repeat_interleave(lanes).repeat(len(choices))
            _,_,value,answer,k = dispatch(model,b,s,expanded,edits.reshape(-1,81))
            calls += k
            lookup = torch.as_tensor(ix,device=p.device)
            value = value.reshape(len(choices),len(ids),lanes)[lookup]
            answer = answer.reshape(len(choices),len(ids),lanes,81)[lookup]
            if t<=2:
                info[t] = dict(ids=ids,mask=mask[:,ids],trial=edits[lookup],value=value,
                               cand=answer,prior=grid[:,rows])
            save(value[:,:,0],answer[:,:,0],funded)
            if lanes==2:
                second = torch.as_tensor(cost==4,device=p.device)[:,None]
                save(value[:,:,1],answer[:,:,1],funded&second)
            if t<=2:
                info[t]["post"] = grid[:,rows]
        work += mask*cost[:,None]
        active = mask & (best.cpu().numpy()<.98) & (work<126)
    assert np.all(work.reshape(w,-1,WIDTH).sum(2)+remaining==1024) and work.max()<=126
    assert 2 in info
    return dict(grid=grid.cpu().numpy(),work=work,best=best,calls=calls,aux=aux,info=info)


def parity(full,names,direct,key):
    i = names.index(key)
    for field in ("grid","work"):
        assert np.array_equal(full[field][i],direct[field][0]),(key,field)
    assert torch.equal(full["best"][i],direct["best"][0]),key
    for stage,q in direct["info"].items():
        f = full["info"][stage]
        m = f["mask"][i]
        assert np.array_equal(f["ids"][m],q["ids"])
        lanes = 1 if key.startswith("single-") else 2
        for field in ("trial","value","cand"):
            assert torch.equal(f[field][i,m,:lanes],q[field][0]),(key,stage,field)
        assert torch.equal(f["post"][i,m],q["post"][0])
