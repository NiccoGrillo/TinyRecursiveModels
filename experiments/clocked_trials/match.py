"""Same two private slots and compute, changing only the intervention."""
import numpy as np
import torch

from experiments.adaptive_depth.replicate import route
from experiments.adaptive_depth.live import take,put
from experiments.adaptive_depth.roll import prefix,observe,N
from .trial import shortlist

KINDS = ("other","sign","reset")


def signed(blank,edited,sign):
    """Same orthogonal transformation for the displacements of both copies."""
    delta = edited.float()-blank.float()
    transformed = (blank.float()+sign*delta).to(blank.dtype)
    actual = transformed.float()-blank.float()
    def lengths(d):
        d = d.view(-1,2,d.shape[-1])
        return torch.stack([d[:,0],d[:,1],d[:,0]-d[:,1]],1).norm(dim=2)
    error = (lengths(actual)/lengths(delta).clamp_min(1.e-9)-1).abs().amax()
    return transformed,error


def random_direction(original,noise):
    v = noise/noise.norm(dim=-1,keepdim=True).clamp_min(1.e-9)
    norm = original.float().norm(dim=-1,keepdim=True)
    out = (v*norm).to(original.dtype)
    return out, (out.float().norm(dim=-1,keepdim=True)/norm.clamp_min(1.e-9)-1).abs().amax()


def choose(p,inp,random=None):
    sites,order = shortlist(inp,p)
    pivot = sites[:,0]
    row = torch.arange(len(inp),device=p.device)
    ranked = order[row,pivot]
    if random is None:
        digits = ranked[:,:2]
    else:
        ranks = random.argsort(dim=1,stable=True)[:,:2]+2
        digits = ranked.gather(1,ranks)
    return pivot,digits+2


def injected(model,state,context):
    injection,cos = context
    kw = dict(cos_sin=cos)
    hi,lo = state.z_H,state.z_L
    for _ in range(model.config.H_cycles):
        for _ in range(model.config.L_cycles):
            lo = model.inner.L_level(lo,hi+injection,**kw)
        hi = model.inner.update_answer(hi,lo,**kw)
    return type(state)(hi,lo)


@torch.inference_mode()
def run(model,x,kind,seed,pool,check=False):
    """All decisions finish before access to labels. No writes from children to parent."""
    assert kind in ("pair",*KINDS)
    b,_,_,parent,p,c,g,stop = prefix(model,x)
    dev = p.device
    rng = torch.Generator(device=dev).manual_seed(410000+100003*seed+pool)
    best = c.clone()
    grid = g.clone()
    first = g.clone()
    first_rows = np.zeros(N,bool)
    dim = model.config.hidden_size
    errors = []

    def accept(rows,value,candidate):
        grid[rows] = torch.where((value>best[rows])[:,None],candidate,grid[rows])
        best[rows] = torch.maximum(value,best[rows])

    def advance(i,d,q):
        rows = torch.as_tensor(i,device=dev)
        batch = {k:v[rows] for k,v in b.items()}
        state = take(parent,rows)
        scores = []
        for _ in range(q):
            state,z = model.step(state,batch)
            now,value,out = observe(z,batch["inputs"])
            accept(rows,value,out)
            scores.append(value)
        p[rows] = now
        put(parent,rows,state)
        return torch.stack(scores,1).cpu().numpy()

    def probe(i,k,lanes):
        assert np.all(k==k[0]) and tuple(lanes)==(0,1)
        rows = torch.as_tensor(i,device=dev)
        copies = rows.repeat_interleave(2)
        batch = {a:v[copies] for a,v in b.items()}
        state = take(parent,copies)
        random = torch.rand((N,7),device=dev,generator=rng)[rows] if kind=="other" else None
        pivot,digits = choose(p[rows],b["inputs"][rows],random)
        ii = torch.arange(len(copies),device=dev)
        pos = pivot.repeat_interleave(2)
        j = pos+model.inner.puzzle_emb_len
        temp = batch["inputs"].clone()
        temp[ii,pos] = digits.flatten().to(temp.dtype)
        altered = dict(batch,inputs=temp)
        if kind=="reset":
            noise = torch.randn((N,2,dim),device=dev,generator=rng)[rows].flatten(0,1)
            value,error = random_direction(state.z_H[ii,j],noise)
            state.z_H[ii,j] = value
            errors.append(error)
            mid,_ = model.step(state,batch)
        elif kind=="sign":
            full,cos = model.outer_context(altered)
            original,_ = model.outer_context(batch)
            if check and k[0]==0:
                native,_ = model.step(state,altered)
                control = injected(model,state,(full,cos))
                assert torch.equal(native.z_H,control.z_H) and torch.equal(native.z_L,control.z_L)
                assert torch.equal(original[ii,j][::2],original[ii,j][1::2])
            signs = torch.randint(0,2,(N,dim),device=dev,generator=rng)[rows].float()*2-1
            value,error = signed(original[ii,j],full[ii,j],signs.repeat_interleave(2,dim=0))
            original[ii,j] = value
            errors.append(error)
            mid = injected(model,state,(original,cos))
        else:
            mid,_ = model.step(state,altered)
        _,z = model.step(mid,batch)
        _,value,out = observe(z,batch["inputs"])
        for j in (0,1):
            accept(rows,value[j::2],out[j::2])
        if k[0]==0:
            first_rows[i] = True
            first[rows] = grid[rows]
        return value.view(-1,2).cpu().numpy()

    stopped = stop.cpu().numpy()
    work,depth,offers,saved,calls = route("cycle",c.cpu().numpy(),stopped,advance,probe)
    assert np.array_equal(first_rows,~stopped)
    assert not check or first_rows.any()
    err = float(torch.stack(errors).max()) if errors else 0.
    assert err<.01
    return dict(work=work.tolist(),depth=depth.tolist(),offers=offers.tolist(),
                saved=saved.tolist(),calls=calls,error=err,active=first_rows.tolist(),
                grids=torch.stack((g,first,grid),dim=1).cpu().numpy())
