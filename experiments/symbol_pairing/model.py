"""Symbol correspondence across positions and a signed two-list decision."""
from itertools import combinations

import torch
from torch import nn
import torch.nn.functional as F

KEYS = ("hist","blank","sites","symbols","oldsite","stage")
ARMS = ("joint","parent","add","first","second","local","swap","marginal")
PAIRS = list(combinations(range(4),2))


def masks(sites,gen):
    """Return new-to-old digit indices and trial swaps, independent of responses."""
    pos = torch.arange(81,device=sites.device)
    query = (pos[None,:,None]==sites[:,None]).any(-1)
    perm = torch.rand(len(sites),81,9,device=sites.device,generator=gen).argsort(-1)
    perm = torch.where(query[:,:,None],torch.arange(9,device=sites.device),perm)
    swap = torch.rand(len(sites),81,1,device=sites.device,generator=gen)<.5
    return perm,swap


def transform(obs,arm,perm,swap):
    assert set(obs)==set(KEYS) and arm in ARMS
    h = obs["hist"].float()
    if arm=="local":
        h = h.gather(3,perm[:,None].expand_as(h))
    old,mid,now,a,b = h.unbind(1)
    if arm=="swap":
        a,b = torch.where(swap,b,a),torch.where(swap,a,b)
    if arm=="parent":
        a,b = mid,mid
    if arm=="first":
        b = a
    if arm=="second":
        a = b
    pos = torch.arange(81,device=h.device)
    marks = [obs["blank"],(pos[None,:,None]==obs["sites"][:,None]).any(2),
             (pos[None]==obs["oldsite"][:,None]),(obs["stage"][:,None]/3)]
    def view(x,y):
        delta = x-y
        f = [old,mid,now,x,y,x-mid,y-mid,delta,now-mid,now-old,
             delta.sign(),(x+y)*.5-mid]
        return torch.stack(f+[z[:,:,None].expand_as(x) for z in marks],-1)
    parts = (view(a,mid),view(b,mid)) if arm=="add" else (view(a,b),view(b,a))
    return torch.stack(parts,1).transpose(2,3).contiguous()


def coverage_labels(symbols,truth):
    hit = (symbols==truth[:,:,None]).long()
    signs = hit[:,:,0]-hit[:,:,1]
    pair = torch.tensor(PAIRS,device=symbols.device)
    return signs[:,pair[:,0]]*signs[:,pair[:,1]]


def field_labels(answer,perm,arm):
    if arm=="local":
        return (perm==answer[:,:,None]).long().argmax(-1)
    return answer


def trial_margins(obs):
    """Evaluate the same shortlisted symbols in all five observed distributions."""
    h = obs["hist"].float()
    loc = obs["sites"].long()
    d = obs["symbols"].long()
    r = torch.arange(len(loc),device=h.device)
    vals = h.transpose(1,2)[r[:,None],loc]
    q = vals.gather(-1,d[:,:,None].expand(-1,-1,5,2))
    return (q[:,:,:,0]-q[:,:,:,1]).transpose(1,2)


def products(x):
    return torch.stack([x[...,i]*x[...,j] for i,j in PAIRS],-1)


def cheap(obs):
    old,mid,now,a,b = trial_margins(obs).unbind(1)
    d = obs["symbols"]
    signed = F.one_hot(d[:,:,0].long(),9)-F.one_hot(d[:,:,1].long(),9)
    eq = torch.stack([-(signed[:,i]*signed[:,j]).sum(1) for i,j in PAIRS],1)
    return dict(leader=torch.ones_like(eq),equality=eq,trial_sign=products(a-b),
                motion=products(now-mid),mixture=(products(a)+products(b))*.5,
                means=products((a+b)*.5))


class FieldBlock(nn.Module):
    """Four position matrices shared by all symbols. No fixed graph."""
    def __init__(self,width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.pos = nn.Parameter(torch.randn(4,81,81)*.025)
        self.value = nn.Linear(width,width,bias=False)
        self.out = nn.Sequential(nn.Linear(3*width,2*width),nn.SiLU(),nn.Linear(2*width,width))

    def forward(self,h):
        x = self.norm(h)
        v = self.value(x)
        grouped = v.reshape(len(v),9,81,4,-1)
        mixed = torch.einsum("bspgd,gqp->bsqgd",grouped,self.pos).reshape_as(v)
        across = v.mean(1,keepdim=True).expand_as(v)
        return h+self.out(torch.cat((x,mixed,across),-1))


class Reader(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.stem = nn.Linear(16,width)
        self.blocks = nn.ModuleList(FieldBlock(width) for _ in range(3))
        self.norm = nn.LayerNorm(width)
        self.digit = nn.Linear(width,1)
        self.candidate = nn.Sequential(nn.Linear(width+16,64),nn.SiLU(),nn.Linear(64,32))
        # Symmetric context (64 + 12 + 1), signed products (32 + 16 + 1 + 1).
        self.head = nn.Sequential(nn.Linear(127,128),nn.SiLU(),nn.Linear(128,64),
                                  nn.SiLU(),nn.Linear(64,2))
        self.register_buffer("pairs",torch.tensor(PAIRS))

    def forward(self,x,sites,symbols):
        n = len(x)
        f = x.flatten(0,1)
        h = self.stem(f)
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        logits = self.digit(h).squeeze(-1).transpose(1,2).float().reshape(n,2,81,9)
        loc = sites.repeat_interleave(2,0)
        sym = symbols.repeat_interleave(2,0)
        rows = torch.arange(2*n,device=x.device)[:,None,None]
        raw = f[rows,sym,loc[:,:,None]]
        q = self.candidate(torch.cat((h[rows,sym,loc[:,:,None]],raw),-1)).float()
        u,w = q.unbind(2)
        r0,r1 = raw.float().unbind(2)
        # Reversing a single list negates its difference and leaves its total intact.
        sign = (r0[:,:,7]-r1[:,:,7]).sign()
        diff = torch.cat((u-w,r0-r1,sign.unsqueeze(-1)),-1)
        center = (u+w)*.5
        i,j = self.pairs.unbind(1)
        match = (sym[:,i,:,None]==sym[:,j,None,:]).float()
        shared = match.sum((-1,-2))
        same = match.diagonal(dim1=-2,dim2=-1).sum(-1)
        rel = torch.cat([block.pos for block in self.blocks])
        left,right = loc[:,i],loc[:,j]
        links = (rel[:,left,right]+rel[:,right,left]).permute(1,2,0)
        context = torch.cat((center[:,i]+center[:,j],(center[:,i]-center[:,j]).abs(),
                             links,shared.unsqueeze(-1)),-1)
        signed = torch.cat((diff[:,i]*diff[:,j],(2*same-shared).unsqueeze(-1)),-1)
        plus,minus = self.head(torch.stack((torch.cat((context,signed),-1),
                                torch.cat((context,-signed),-1)),2)).float().unbind(2)
        decision = torch.stack(((plus[:,:,0]+minus[:,:,0])*.5,
                                (plus[:,:,1]-minus[:,:,1])*.5),-1)
        return decision.reshape(n,2,6,2).mean(1),logits


def losses(output,targets):
    y,z = output
    truth,board,blank,sites = targets
    present = truth.ne(0)
    coverage = F.binary_cross_entropy_with_logits(y[:,:,0],present.float())
    orient = F.binary_cross_entropy_with_logits(y[:,:,1],(truth>0).float(),reduction="none")
    orient = (orient*present).sum()/present.sum().clamp_min(1)
    cell = F.cross_entropy(z.mean(1).transpose(1,2),board,reduction="none")
    dense = (cell*blank).sum()/blank.sum()
    query = cell.gather(1,sites).mean()
    return torch.stack((orient,coverage,dense,query))


def marginal(z,sites,symbols):
    r = torch.arange(len(z),device=z.device)[:,None,None]
    def margins(x):
        selected = x[r,sites[:,:,None],symbols]
        return selected[:,:,0]-selected[:,:,1]
    first,second = z.unbind(1)
    return products(margins(z.mean(1))),.5*(products(margins(first.softmax(-1)))+
                                             products(margins(second.softmax(-1))))
