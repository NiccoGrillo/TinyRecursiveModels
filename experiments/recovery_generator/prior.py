"""A shared observer with two spatial hypotheses and an exact identity choice."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from ..conditional_paths.proposal import Block, phases, unit
else:
    from proposal import Block, phases, unit


ARMS = ("paired", "private", "single")
MODES = ("policy", "left", "right", "private", "displace", "reverse")
K, ROLES, ACTIONS = 4, 16, 3
OBSERVE, RELEASE, DEPTH = 6, 18, 42
BATCH, STEPS, RESERVED = 4, 6000, 8192
LR, WARM, EMA = .00035, 300, .995
CHECKS = (250, 1500, 3000, 4500, 6000)


def rate(t):
    p = max(0., t-WARM)/(STEPS-WARM)
    return LR * min(1.,t/WARM) * (.1+.9*(1+math.cos(math.pi*p))/2)


def subsets(valid, reserved=RESERVED, n=128):
    hit = valid.cpu()
    empty, mixed = ~hit.any(1), hit.any(1) & ~hit.all(1)
    masks = (empty, mixed, torch.ones_like(empty))
    diagnostic = [m[:reserved].nonzero().flatten()[:n] for m in masks[:2]]
    groups = [m[reserved:].nonzero().flatten()+reserved for m in masks]
    if not all(len(g) for g in groups) or any(len(d) != n for d in diagnostic):
        raise ValueError("insufficient panels for a sampling stratum")
    return groups, torch.cat(diagnostic)


def plan(groups, seed, steps=STEPS):
    rng = torch.Generator().manual_seed(seed+316509)
    for t in range(1, steps+1):
        yield t, torch.cat([g[torch.randint(len(g), (n,), generator=rng)]
                            for g,n in zip(groups, (2,1,1), strict=True)])


def evidence(p, own, edges, arm, mode, dropout):
    """Replace withheld histories by the recipient's *actual* first six steps."""
    if arm not in ARMS or mode not in MODES:
        raise ValueError("unknown source policy")
    if mode != "policy" and (arm != "paired" or dropout is not None):
        raise ValueError("replays require an intact paired deployment")
    if mode == "private" or arm == "private":
        return own, own
    row = torch.arange(len(p), device=p.device)[:,None]
    a, b = p[row,edges[...,0]].float(), p[row,edges[...,1]].float()
    if mode == "reverse":
        a,b = b,a
    if mode == "displace":
        b = b.roll(max(1,b.size(2)//3),2)
    if mode == "left" or arm == "single":
        b = a
    if mode == "right":
        a = b
    if dropout is None:
        return a,b
    d = dropout[...,None,None,None]
    return (torch.where(d < .1, own, torch.where(d < .2,b,a)),
            torch.where(d < .1, own, torch.where((d >= .2) & (d < .3),a,b)))


@dataclass
class Choice:
    fields: torch.Tensor       # [B,K,2,L,D], additive to the embedded input
    gate: torch.Tensor         # [B,K,2,L]
    logits: torch.Tensor       # [B,K,3], action zero is exactly ordinary
    priority: torch.Tensor     # [B,K,2,L], read only for localization supervision

    def select(self, ids=None):
        if ids is None:
            ids = self.logits.argmax(-1)
        i = ids.clamp_min(1)-1
        axis = i[...,None,None,None].expand(-1,-1,1,*self.fields.shape[-2:])
        active = self.fields.gather(2, axis).squeeze(2)
        return torch.where(ids[...,None,None]==0, torch.zeros_like(active), active)


def sparse_strength(priority, scale):
    """Positive excess above the top-eight-percent boundary, no RMS floor."""
    count = max(1, math.ceil(.08*priority.shape[-1]))
    if count >= priority.shape[-1]:
        raise ValueError("need at least two positions")
    threshold = priority.detach().topk(count+1, dim=-1).values[..., -1:]
    return 1.5*scale.sigmoid()*torch.tanh(2.*F.relu(priority-threshold))


class Prior(nn.Module):
    """Learn two distinct queries, spatial supports and low-rank directions."""
    def __init__(self, d, v, shape, width=96, rank=32):
        super().__init__()
        self.shape = tuple(shape)
        angle = phases(shape, width//4)
        self.register_buffer("cos",angle.cos(),persistent=False)
        self.register_buffer("sin",angle.sin(),persistent=False)
        self.state = nn.Linear(d,48,bias=False)
        self.record = nn.Sequential(nn.Linear(3*v,48),nn.SiLU(),nn.LayerNorm(48))
        self.context = nn.Linear(3*48 + 3*48 + ROLES,width)
        self.blocks = nn.ModuleList([Block(width),Block(width)])
        self.norm = nn.LayerNorm(width)
        self.focus = nn.Linear(width,2)
        self.key = nn.Linear(width,rank)
        self.query = nn.Linear(width,rank)
        self.position = nn.Linear(width,rank)
        self.modulate = nn.Linear(width,2*rank)
        self.amplitude = nn.Linear(rank,1)
        self.write = nn.Linear(rank,d,bias=False)
        self.router = nn.Sequential(nn.Linear(3*width,width),nn.SiLU(),nn.Linear(width,3))

    def forward(self, x, z4, z6, own, donors, edges, roles, arm, mode="policy", dropout=None):
        """Only observations available at step six enter either decision."""
        n,k,l,d = z6.shape
        if (l!=math.prod(self.shape) or x.shape!=(n,l,d) or z4.shape!=z6.shape or
                own.shape!=donors.shape or own.shape[:4]!=(n,k,l,3) or
                roles.shape!=(n,k,ROLES) or edges.shape!=(n,k,2)):
            raise ValueError("unaligned early readouts")
        a,b = evidence(donors, own, edges, arm, mode, dropout)
        def encode(t):
            early,mid,last = t.float().unbind(-2)
            return self.record(torch.cat((last,mid-early,last-mid),-1))
        own_r, left, right = encode(own), encode(a), encode(b)
        now = self.state(unit(z6))
        features = torch.cat((self.state(unit(x))[:,None].expand(-1,k,-1,-1),
            now, now-self.state(unit(z4)), own_r, (left+right)*.5, left*right,
            roles[:,:,None].expand(-1,-1,l,-1)), -1)
        h = self.context(features.flatten(0,1))
        for layer in self.blocks:
            h = layer(h,self.cos,self.sin)
        h = self.norm(h).unflatten(0,(n,k))
        focus = self.focus(h).transpose(-1,-2)
        summary = focus.softmax(-1) @ h
        logits = self.router(torch.cat((h.mean(-2),summary.flatten(-2)),-1)).float()
        key, query = self.key(h), self.query(summary)
        score = focus + (query @ key.transpose(-1,-2))/math.sqrt(query.size(-1))
        bias, gain = self.modulate(summary).chunk(2,-1)
        code = (self.position(h)[:,:,None]*(1+gain.tanh()[...,None,:])+bias[...,None,:]).tanh()
        gate = sparse_strength(score.float(), self.amplitude(code).squeeze(-1).float())
        # Bound local strength relative to the original token embedding. Different
        # sites can have exactly zero writes, including the entire identity arm.
        scale = x.float().square().mean(-1, keepdim=True).sqrt()
        fields = unit(self.write(code))*gate[...,None]*scale[:,None,None]
        return Choice(fields, gate, logits, score)


def assignments(k, device):
    """All joint decisions for this training width. No enumeration in inference."""
    if not 1 <= k <= K:
        raise ValueError("exact training enumeration is bounded to four workers")
    numbers = torch.arange(ACTIONS**k, device=device)
    powers = ACTIONS**torch.arange(k-1,-1,-1,device=device)
    return (numbers[:,None]//powers)%ACTIONS


@torch.no_grad()
def portfolios(answers, energies, scores, valid, plans):
    """Compute utilities after recomputing duplicate handling inside each panel.

    The concatenated arrays are [B,4K,...]: sources, native, field A, field B.
    No panel can use a nomination from a counterfactual action.
    """
    k = plans.shape[1]
    if answers.size(1)!=4*k or any(z.shape!=answers.shape[:2] for z in (energies,scores,valid)):
        raise ValueError("expected one source set and three answers per recipient")
    index = torch.arange(k,device=answers.device)
    ids = torch.cat((index.expand_as(plans), k+plans*k+index),1)
    same = (answers[:,:,None]==answers[:,None,:]).all(-1)
    duplicate = same[:,ids[:,:,None],ids[:,None,:]]
    e = energies[:,ids]
    order = torch.arange(2*k,device=e.device)
    lower = e[...,None] > e[...,None,:]
    earlier = (e[...,None] == e[...,None,:]) & (order[:,None]>order)
    skip = (duplicate & (lower | earlier)).any(-1)
    winner = scores[:,ids].masked_fill(skip,-torch.inf).argmax(-1)
    h = valid[:,ids]
    picked = h.gather(-1,winner[...,None]).squeeze(-1)
    have = h.any(-1)
    utility = picked.float()+.5*have.float()+.125*h[...,k:].float().mean(-1)
    return utility, picked, have, winner


def policy(logits, utility, plans):
    """Differentiate the exact expectation at the observed noise, not one sample."""
    lane = torch.arange(logits.size(1),device=logits.device)
    logp = logits.log_softmax(-1)
    mass = logp[:,lane,plans].sum(-1).exp()
    reward = utility.detach()-utility[:,:1].detach()
    entropy = -(logp.exp()*logp).sum(-1).mean()
    return -(mass*reward).sum(1).mean(), entropy
