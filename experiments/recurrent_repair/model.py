"""One shared updater over two alternative boards. No puzzle geometry or verifier."""
import torch
from torch import nn
import torch.nn.functional as F

ARMS = ("exchange","independent","static","parent","pooled")
SEEDS = (17,47,83)
STEPS = (2,4,8)
WIDTH = 32


def observations(x,hist,arm):
    """Only original tokens and five public digit-mass arrays enter the encoder."""
    assert hist.shape==(len(x),5,81,9) and arm in (*ARMS,"first","second")
    old,mid,now,a,b = hist.float().unbind(1)
    if arm=="parent":
        a,b = old,now
    elif arm=="pooled":
        a,b = (a+b)*.5,now
    elif arm=="first":
        b = a
    elif arm=="second":
        a = b
    clue = (x[:,:,None]==torch.arange(2,11,device=x.device)).float()
    blank = (x[:,:,None]==1).float().expand_as(clue)
    def log(p):
        return p.clamp_min(1.e-7).log()*.125
    def lane(q):
        return torch.stack((blank,clue,old,mid,now,q,mid-old,now-mid,q-mid,q-now,
                            log(old),log(mid),log(now),log(q),log(q)-log(mid),log(now)-log(old)),-1)
    return torch.stack((lane(a),lane(b)),1).transpose(2,3).contiguous()


def link(arm):
    return arm if arm in ("static","independent") else "exchange"


def sender(h,initial,previous,kind):
    if kind=="independent":
        return previous
    if kind=="static":
        return initial.flip(1)
    assert kind=="exchange"
    return h.flip(1)


class Repair(nn.Module):
    """Shared symbol-axis state. Every operation before fusion is private in independent."""
    def __init__(self,maps):
        super().__init__()
        w = WIDTH
        self.register_buffer("maps",torch.as_tensor(maps,dtype=torch.float32))
        assert self.maps.shape==(4,81,81)
        self.stem = nn.Sequential(nn.Linear(16,w),nn.SiLU(),nn.Linear(w,w),nn.LayerNorm(w))
        self.value = nn.Linear(w,w,bias=False)
        self.feedback = nn.Parameter(torch.randn(w)*.12)
        self.update = nn.Sequential(nn.Linear(5*w,2*w),nn.SiLU(),nn.Linear(2*w,2*w))
        self.norm = nn.LayerNorm(w)
        self.digit = nn.Linear(w,1)
        self.fuse = nn.Sequential(nn.Linear(w*2,w),nn.SiLU(),nn.Linear(w,1))

    def forward(self,x,kind,rounds=8):
        assert rounds in STEPS
        n = len(x)
        initial = self.stem(x)
        previous = h = initial
        blank,clue = (x[...,k] for k in (0,1))
        belief = x[...,5]
        pairs,solos = [],[]
        for t in range(1,rounds+1):
            # One soft distribution per private lane. Reinject the clues each round.
            p = belief*blank+clue
            v = self.value(h)+(p[...,None]*self.feedback).to(h.dtype)
            fields = v.reshape(n*2,9,81,4,-1)
            context = torch.einsum("bspgd,gqp->bsqgd",fields,self.maps).reshape_as(v)
            cell = v.mean(2,keepdim=True).expand_as(v)
            message = sender(h,initial,previous,kind)
            data = torch.cat((h,initial,context,cell,message),-1)
            change,gate = self.update(data).chunk(2,-1)
            previous,h = h,self.norm(h+gate.sigmoid()*change)
            private = self.digit(h).squeeze(-1).float()
            belief = private.softmax(2)
            if t in STEPS:
                a,b = h.unbind(1)
                # The same expressive terminal classifier is available even without exchange.
                fused = self.fuse(torch.cat(((a+b)*.5,(a-b).abs()),-1)).squeeze(-1).float()
                pairs.append((fused+private.mean(1)).transpose(1,2))
                solos.append(private.transpose(2,3))
        return torch.stack(pairs,1),torch.stack(solos,1)


def objective(pred,y,blank):
    joint,private = pred
    scores = torch.cat((joint.unsqueeze(2),private),2)
    per = F.cross_entropy(scores.reshape(-1,9),y[:,None,None].expand(scores.shape[:-1]).reshape(-1),
                          reduction="none").reshape(scores.shape[:-1])
    per = (per*blank[:,None,None]).sum((0,3))/blank.sum()
    return (.8*per[:,0]+.1*(per[:,1]+per[:,2]))@per.new_tensor([.15,.25,.60])


def grids(logits,x):
    return torch.where(x==1,logits.argmax(-1)+2,x)
