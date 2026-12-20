"""Candidate-level recurrent revision. No scoring function enters this model."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from ..conditional_paths.proposal import Block, phases
else:
    from proposal import Block, phases


ARMS = ("paired","private")
MODES = ("policy","own","displace","unlinked")
K, CLOCKS, ROUNDS = 4, 3, 4
STEPS, BATCH, RESERVED = 8000, 8, 8192
PEAK, WARM, EMA = .00035, 400, .995
CHECKS = (250, 1000, 2000, 4000, 6000, 8000)


def rate(t):
    a = max(0,t-WARM)/(STEPS-WARM)
    return PEAK*min(1.,t/WARM)*(.1+.9*(1.+math.cos(math.pi*a))/2.)


def subsets(valid, reserved=RESERVED, n=128):
    hit = valid.cpu()
    empty, mixed = ~hit.any(1), hit.any(1) & ~hit.all(1)
    diagnostic = [m[:reserved].nonzero().flatten()[:n] for m in (empty,mixed)]
    groups = [m[reserved:].nonzero().flatten()+reserved
              for m in (empty,mixed,torch.ones_like(empty))]
    if not all(len(g) for g in groups) or any(len(d) != n for d in diagnostic):
        raise ValueError("insufficient panels for a sampling stratum")
    return groups, torch.cat(diagnostic)


def plan(groups, seed, steps=STEPS):
    """Same draws, orientation and ordered anchors for paired and private."""
    rng = torch.Generator().manual_seed(seed+873952)
    for t in range(1,steps+1):
        ix = torch.cat([g[torch.randint(len(g),(n,),generator=rng)]
                        for g,n in zip(groups,(4,2,2),strict=True)])
        order = torch.rand(BATCH,K,generator=rng).argsort(1)
        mask = torch.rand(BATCH,K,generator=rng) < .125
        yield t,ix,order,mask,int(torch.randint(8,(),generator=rng))


def gather(data, order):
    return data[torch.arange(len(order),device=order.device)[:,None], order]


@torch.no_grad()
def target(grid, reference, valid, sister, sister_valid):
    """Per anchor, closest whole verified answer. Never condition on the peer."""
    bank = torch.cat((reference[:,None].byte(),grid,sister),1)
    allowed = torch.cat((torch.ones_like(valid[:,:1]),valid,sister_valid),1)
    distance = (grid[:,:,None] != bank[:,None]).sum(-1)
    ids = distance.masked_fill(~allowed[:,None],grid.size(-1)+1).argmin(-1)
    return gather(bank, ids)


def observed(grid,p,order,arm,mode,drop):
    if arm not in ARMS or mode not in MODES:
        raise ValueError("unregistered intervention")
    if mode != "policy" and (arm != "paired" or drop is not None):
        raise ValueError("interventions require the paired deployment")
    a, left = gather(grid,order), gather(p,order).float()
    if arm == "private" or mode == "own":
        return a,left,a,left
    b, right = a.roll(-1,1), left.roll(-1,1)
    if mode == "displace":
        offset = max(1,a.size(-1)//3)
        b, right = b.roll(offset,2), right.roll(offset,2)
    if mode == "unlinked":
        right = torch.cat((right.roll(-1,1)[...,:-1,:],right[...,-1:,:]),-2)
    if drop is not None:
        b = torch.where(drop[...,None],a,b)
        right = torch.where(drop[...,None,None,None],left,right)
    return a,left,b,right


@dataclass
class Stage:
    logp: torch.Tensor       # [B,K,L,V], normalized log probabilities
    edit: torch.Tensor       # [B,K,L], odds in log space of changing anchor
    pointer: torch.Tensor    # [B,K,L], log odds of copy vs generating a third value


@dataclass
class Result:
    anchor: torch.Tensor
    peer: torch.Tensor
    alternative: torch.Tensor
    stages: list

    @property
    def grid(self):
        return self.stages[-1].logp.argmax(-1).byte()


def distribution(raw, own, alt):
    """Factor every vocabulary value into exactly one edit action."""
    edit, pointer = raw[...,-2:].float().unbind(-1)
    new = raw[...,:-2].float().masked_fill(own | alt, -torch.inf).log_softmax(-1)
    conditional = torch.where(alt,F.logsigmoid(pointer[...,None]),
                              F.logsigmoid(-pointer[...,None])+new)
    logp = torch.where(own,F.logsigmoid(-edit[...,None]),F.logsigmoid(edit[...,None])+conditional)
    return Stage(logp,edit,pointer)


class Revision(nn.Module):
    """Reconsider each complete draft with a fixed pair of recorded witnesses."""
    def __init__(self, shape=(30,30), v=6, width=96):
        super().__init__()
        if v < 3 or len(shape) != 2 or width%16:
            raise ValueError("need a grid, at least three tokens, width divisible by 16")
        self.shape = tuple(shape)
        angle = phases(shape,width//4)
        self.register_buffer("cos",angle.cos(),persistent=False)
        self.register_buffer("sin",angle.sin(),persistent=False)
        self.register_buffer("eye",torch.eye(v),persistent=False)
        self.history = nn.Sequential(nn.Linear(4*v,32),nn.SiLU(),nn.LayerNorm(32))
        self.context = nn.Linear(3*32+2*v+1,width)
        self.embed = nn.Linear(3*v,width,bias=False)
        self.phase = nn.Parameter(torch.randn(ROUNDS,width)*.02)
        self.norm = nn.LayerNorm(width)
        self.local = nn.Sequential(nn.Conv2d(width,width,3,padding=1,groups=4),
                                   nn.SiLU(),nn.Conv2d(width,width,1))
        self.global_block = Block(width)
        self.head = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,v+2))
        with torch.no_grad():
            self.head[-1].bias[-2] = -4.5

    def forward(self, x, grid, p, order, arm, mode="policy", drop=None):
        """Only puzzle tokens, 42-step grids and 18,30,42 observations.

        For output j the anchor is order[j] and the peer is order[j+1].
        In private mode both records are from that single anchor.
        """
        n,k,l = grid.shape
        v = len(self.eye)
        if x.shape != (n,l) or k < 2 or p.shape != (n,k,l,CLOCKS,v) or (
                order.shape != (n,k) or math.prod(self.shape) != l):
            raise ValueError("misaligned observation shapes")
        a,left,b,right = observed(grid,p,order,arm,mode,drop)
        own = self.eye[a.long()]
        # Always expose an active pointer to the private control. On agreement
        # both networks can copy the best alternative from the original history.
        historical = left.amax(-2).masked_fill(own.bool(),-torch.inf).argmax(-1)
        other = torch.where(a != b,b.long(),historical)
        alt = self.eye[other]
        def encode(one,prob):
            first,mid,last = prob.unbind(-2)
            return self.history(torch.cat((one,last,last-mid,mid-first),-1))
        u, w = encode(own,left), encode(self.eye[b.long()],right)
        token = self.eye[x.long()][:,None].expand_as(own)
        h0 = self.context(torch.cat((token,u,w,u*w,alt,(a!=b).float()[...,None]),-1))
        draft = previous = own
        steps = []
        hidden = torch.zeros_like(h0)
        for i in range(ROUNDS):
            feedback = self.embed(torch.cat((draft,draft-own,draft-previous),-1))
            state = self.norm(hidden+h0+feedback+self.phase[i])
            local = state.reshape(n*k,*self.shape,-1).movedim(-1,1)
            pos = self.local(local).flatten(2).transpose(1,2)
            hidden = self.global_block(state.flatten(0,1)+pos,self.cos,self.sin).unflatten(0,(n,k))
            stage = distribution(self.head(hidden),own.bool(),alt.bool())
            steps.append(stage)
            previous,draft = draft,stage.logp.exp()
        return Result(a,b,other.byte(),steps)


def objective(result, y):
    """Dense supervision at every round, normalized per whole draft."""
    change = result.anchor != y
    n = change.sum(-1)
    def cost(s):
        loss = -s.logp.gather(-1,y.long()[...,None]).squeeze(-1)
        nll = loss.sum(-1)/(n+4)
        # Separate the weakest necessary edit from the strongest false alarm.
        # A fully correct anchor has no such pair. It still pays its whole NLL.
        low = s.edit.masked_fill(~change,1.e4).amin(-1)
        high = s.edit.masked_fill(change,-1.e4).amax(-1)
        rank = F.softplus(1.+high-low)*((n>0)&(n<change.shape[-1]))
        return nll.mean(),rank.mean()
    values = torch.stack([torch.stack(cost(s)) for s in result.stages])
    w = values.new_tensor([1.,2.,3.,4.])
    nll,rank = ((w[:,None]*values).sum(0)/w.sum()).unbind()
    return nll+.08*rank, torch.stack((nll,rank,values[-1,0])).detach()
