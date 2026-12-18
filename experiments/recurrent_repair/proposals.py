"""Convert a new estimate into two temporary inputs for the existing executor."""
import torch
from experiments.live_pairing.choice import edit, short, products

OPTIONS = ("fixed","front",*(f"{key}-{k}" for key in ("bridge","shift","certain","split")
                             for k in (1,2,4,8) if key!="split" or k!=8))


def digit_mass(p):
    return p/p.sum(-1,keepdim=True).clamp_min(1.e-12)


def propose(x,p,q,option):
    assert option in OPTIONS
    if option in ("fixed","front"):
        sites,_ = short(x,p if option=="fixed" else q)
        rows = torch.arange(len(x),device=x.device)
        digits = q.argsort(dim=2,descending=True,stable=True)[rows[:,None],sites,:2]
        obs = dict(hist=q[:,None].half(),sites=sites,symbols=digits)
        act = 4+products(obs,0).flatten(1).argmax(1)
        return edit(x,sites,digits,act)
    name,k = option.split("-")
    k = int(k)
    val,d = q.max(-1)
    old = digit_mass(p).gather(-1,d[:,:,None]).squeeze(-1)
    if name=="certain":
        score = val
    elif name=="shift":
        score = val*(val-old)
    else:
        score = val*(1-old)
    m = 2*k if name=="split" else k
    selected = score.masked_fill(x!=1,-torch.inf).argsort(dim=1,descending=True,stable=True)[:,:m]
    gap = p.sort(-1,descending=True).values
    gap = (gap[:,:,0]-gap[:,:,1]).masked_fill(x!=1,torch.inf)
    pivot = gap.scatter(1,selected,torch.inf).argmin(1)
    rows = torch.arange(len(x),device=x.device)
    pair = q[rows,pivot].argsort(dim=1,descending=True,stable=True)[:,:2]
    result = []
    for lane in range(2):
        sites = selected[:,lane::2] if name=="split" else selected
        z = x.scatter(1,sites,(d.gather(1,sites)+2).to(x.dtype))
        z[rows,pivot] = (pair[:,lane]+2).to(x.dtype)
        result.append(z)
    return torch.stack(result,1)
