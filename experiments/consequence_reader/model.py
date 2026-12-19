"""Residual proposal network. Both readouts and interventions are distributions or tokens."""
import torch
from torch import nn
import torch.nn.functional as F

ARMS = ("paired","guesses","first","second","mean","range","unbound","winner","late","proxy")
WIDTH = 32
ROUNDS = (2,4)
FEATURES = 28
PUBLIC = ("x","h","q","z","edit","r")


def masks(x,edit):
    digits = torch.arange(2,11,device=x.device)
    given = (x[:,:,None]==digits).float()
    tried = ((edit[:,:,:,None]==digits)&(x[:,None,:,None]==1)).float()
    private = tried*(1-tried.flip(1))
    return given,tried,private


def route(k,r,edit,x,ref,flip=None):
    """Hide the excluded responses before deriving any further features."""
    if k=="guesses":
        return ref.expand(-1,2,-1,-1)
    if k=="proxy":
        root = ref.sqrt()
        pair = torch.cat((root,root*ref),1)
        return pair/pair.sum(-1,keepdim=True).clamp_min(1.e-30)*ref.sum(-1,keepdim=True)
    if k=="first":
        return r[:,:1].expand(-1,2,-1,-1)
    if k=="second":
        return r[:,1:].expand(-1,2,-1,-1)
    if k=="mean":
        return r.mean(1,keepdim=True).expand(-1,2,-1,-1)
    if k=="range":
        # The two values at each position-digit survive without path identity.
        return torch.stack((r.amax(1),r.amin(1)),1)
    if k=="winner":
        mismatch = ((r.argmax(-1)+2!=edit)&(edit!=x[:,None])).sum(2)
        conf = (r.amax(-1)*(x[:,None]==1)).sum(2)
        better = (mismatch[:,1]<mismatch[:,0]) | ((mismatch[:,1]==mismatch[:,0])&(conf[:,1]>conf[:,0]))
        return torch.where(better[:,None,None,None],r[:,1:],r[:,:1]).expand(-1,2,-1,-1)
    if k=="unbound":
        assert flip is not None
        return torch.where(flip[:,None,None,None],r.flip(1),r)
    if k=="crossed":
        return r.flip(1)
    if k not in ("paired","late"):
        raise ValueError(k)
    return r


def features(d,kind,flip=None):
    x,h,q,z,edit,raw = (d[k] for k in PUBLIC)
    p6,p8,p10 = h.float().unbind(1)
    r = route(kind,raw,edit,x,p8[:,None],flip)
    given,tried,private = masks(x,edit)
    base = z.softmax(-1)
    delta = r-p8[:,None]
    local = (r*tried).sum(3,keepdim=True)
    shift = (delta*tried).sum(3,keepdim=True)
    pivot_effect = (delta*private).sum((2,3),keepdim=True)
    # Broadcast the response at the point of disagreement to the entire lane.
    # No response from the other lane enters a private encoder.
    def log(p):
        return p.clamp_min(1.e-7).log()*.125
    common = ((x[:,:,None]==1).float(),given,p6,p8,p10,q,base,
              p8-p6,p10-p8,base-p10,log(p10),log(q),log(base),log(p8))
    specific = (tried,private,tried.sum(3,keepdim=True),private.sum(3,keepdim=True),
                r,log(r),delta,log(r)-log(p8)[:,None],r-base[:,None],local,shift,
                pivot_effect,pivot_effect*delta,shift.mean(2,keepdim=True)*16)
    arrays = [v[:,None].expand_as(r) for v in common]+[v.expand_as(r) for v in specific]
    assert len(arrays)==FEATURES
    return torch.stack(arrays,-1).transpose(2,3).contiguous()


class Consequence(nn.Module):
    """Four tied corrections to frozen step-ten scores. State axes are lane, digit, cell, feature."""
    def __init__(self,maps):
        super().__init__()
        w = WIDTH
        self.register_buffer("maps",torch.as_tensor(maps,dtype=torch.float32).clone())
        assert self.maps.shape==(4,81,81)
        self.stem = nn.Sequential(nn.Linear(FEATURES,w),nn.SiLU(),nn.Linear(w,w),nn.LayerNorm(w))
        self.value = nn.Linear(w,w,bias=False)
        self.feedback = nn.Parameter(torch.randn(w)*.12)
        self.update = nn.Sequential(nn.Linear(5*w,2*w),nn.SiLU(),nn.Linear(2*w,2*w))
        self.norm = nn.LayerNorm(w)
        self.digit = nn.Linear(w,1)
        self.fuse = nn.Sequential(nn.Linear(2*w,w),nn.SiLU(),nn.Linear(w,1))
        with torch.no_grad():
            for final in (self.digit,self.fuse[-1]):
                final.weight.mul_(.02)
                final.bias.zero_()

    def forward(self,x,z,late=False):
        n = len(x)
        initial = self.stem(x)
        previous = h = initial
        blank,clue,belief = x[...,0],x[...,1],x[...,6]
        prior = z.transpose(1,2)
        pairs,solos = [],[]
        for t in range(1,5):
            p = belief*blank+clue
            v = self.value(h)+(p[...,None]*self.feedback).to(h.dtype)
            fields = v.reshape(n*2,9,81,4,-1)
            context = torch.einsum("bspgd,gqp->bsqgd",fields,self.maps).reshape_as(v)
            cell = v.mean(2,keepdim=True).expand_as(v)
            message = previous if late else h.flip(1)
            update = self.update(torch.cat((h,initial,context,cell,message),-1))
            change,gate = update.chunk(2,-1)
            previous,h = h,self.norm(h+gate.sigmoid()*change)
            private = self.digit(h).squeeze(-1).float()+prior[:,None]
            belief = private.softmax(2)
            if t in ROUNDS:
                a,b = h.unbind(1)
                fused = self.fuse(torch.cat(((a+b)*.5,(a-b).abs()),-1)).squeeze(-1).float()
                pairs.append((fused+private.mean(1)).transpose(1,2))
                solos.append(private.transpose(2,3))
        return torch.stack(pairs,1),torch.stack(solos,1)


def weights(x,edit):
    tried = (edit[:,0]!=x).float()
    pivot = (edit[:,0]!=edit[:,1]).float()
    blank = (x==1).float()
    return .8*blank/blank.sum(1,keepdim=True)+.1*tried/5+.1*pivot


def objective(pred,y,w):
    joint,private = pred
    scores = torch.cat((joint.unsqueeze(2),private),2)
    per = F.cross_entropy(scores.flatten(0,3),y[:,None,None].expand(scores.shape[:-1]).reshape(-1),
                          reduction="none").reshape(scores.shape[:-1])
    per = (per*w[:,None,None]).sum(3).mean(0)
    return (.8*per[:,0]+.1*(per[:,1]+per[:,2]))@per.new_tensor([.3,.7])
