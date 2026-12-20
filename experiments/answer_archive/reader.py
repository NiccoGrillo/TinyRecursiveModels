"""Score intact answers with their own features, marginal votes or linked histories."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


ARMS = ("private","votes","joint")


def representatives(grids, energy):
    """Retain the lowest-energy occurrence of a complete answer. Earliest on ties."""
    equal = (grids[:,:,None,:]==grids[:,None,:,:]).all(-1)
    index = torch.arange(grids.size(1),device=grids.device)
    lower = (energy[:,None,:]<energy[:,:,None]) | ((energy[:,None,:]==energy[:,:,None]) &
                                                  (index[None,:]<index[:,None]))
    return ~(equal & lower).any(-1)


@dataclass
class Decision:
    score: torch.Tensor
    valid_logit: torch.Tensor
    extent: torch.Tensor
    keep: torch.Tensor

    def choose(self, omit_extent=False):
        s = self.score-self.extent if omit_extent else self.score
        return s.masked_fill(~self.keep,-torch.inf).argmax(-1)


class LocalBlock(nn.Module):
    """No statistics are shared across examples or candidates."""
    def __init__(self,width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv2d(width,width,3,padding=1)
        self.out = nn.Conv2d(width,width,1)

    def forward(self,x):
        h = self.norm(x.movedim(1,-1)).movedim(-1,1)
        return x + self.out(F.silu(self.conv(h)))


class Reader(nn.Module):
    """A rule-free candidate scorer. All arms have the same trainable shapes."""
    def __init__(self, arm, symbols=6, shape=(30,30), width=32, channels=12):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm,self.shape = arm,shape
        self.register_buffer("symbols",torch.eye(symbols),persistent=False)
        self.register_buffer("clock",torch.eye(3),persistent=False)
        self.record = nn.Sequential(nn.Linear(3*symbols,24),nn.SiLU(),nn.Linear(24,channels))
        self.stem = nn.Conv2d(2*symbols+2*channels,width,3,padding=1)
        self.blocks = nn.Sequential(LocalBlock(width),LocalBlock(width),LocalBlock(width))
        self.local = nn.Conv2d(width,8,1)
        self.confidence = nn.Sequential(nn.Linear(8*3+symbols+4,48),nn.SiLU(),nn.Linear(48,1))
        self.cost = nn.Parameter(torch.tensor(-.5))
        self.frequency = nn.Parameter(torch.zeros(symbols))
        # Recover ordinary energy exactly before learning.
        nn.init.zeros_(self.confidence[-1].weight)
        nn.init.zeros_(self.confidence[-1].bias)

    def context(self,one,k,mode):
        # Input [layout, 3*k candidates, positions, symbols].
        b,c,l,v = one.shape
        if mode=="private":
            # Summaries of the same prediction at three spatial scales.
            h = one.view(b*c,*self.shape,v).movedim(-1,1)
            pooled = [one]
            for size in (3,7):
                p = F.avg_pool2d(h,size,1,size//2,count_include_pad=False)
                pooled.append(p.movedim(1,-1).reshape_as(one))
            own = self.record(torch.cat(pooled,-1))
            mean = own.mean(2,keepdim=True).expand_as(own)
            return own,mean
        grids = one.view(b,3,k,l,v)
        votes = grids.mean(2)
        static = self.record(votes.transpose(1,2).reshape(b,l,3*v))
        static = static[:,None].expand(-1,c,-1,-1)
        if mode=="votes":
            # Only same-clock marginal support. No cross-time identities.
            same_time = votes[:,:,None].expand(-1,-1,k,-1,-1).reshape_as(one)
            return self.record(torch.cat((one,same_time,one-same_time),-1)),static
        if mode=="shuffle":
            # Leave every nomination, score, position and marginal count in place.
            # Only the linkage feeding the comparison features is disturbed.
            grids = torch.stack((grids[:,0].roll(1,1),grids[:,1].roll(-1,1),grids[:,2]),1)
        elif mode!="joint":
            raise ValueError(mode)
        # One nonlinear record per whole trajectory. Each occurrence receives
        # its linked history and the mean of all histories for this position.
        linked = self.record(grids.permute(0,2,3,1,4).reshape(b,k,l,3*v))
        linked_now = linked[:,None].expand(-1,3,-1,-1,-1).reshape(b,c,l,-1)
        return linked_now, .5*(static+linked.mean(1,keepdim=True))

    def forward(self,x,grids,energy,shuffle=False):
        b,c,l = grids.shape
        k = c//3
        if (k<1 or 3*k!=c or l!=math.prod(self.shape) or energy.shape!=(b,c)
                or x.shape!=(b,l) or (shuffle and self.arm!="joint")):
            raise ValueError("use aligned readings at three times")
        raw,one = self.symbols[x.long()],self.symbols[grids.long()]
        counts = one.sum(2)-raw.sum(1,keepdim=True)
        a,broadcast = self.context(one,k,"shuffle" if shuffle else self.arm)
        h = torch.cat((raw[:,None].expand_as(one),one,a,broadcast),-1)
        h = self.stem(h.reshape(b*c,*self.shape,-1).movedim(-1,1))
        local = self.local(self.blocks(h)).flatten(2).float()
        # A small defect can be significant even in a long sequence.
        pooled = torch.cat((local.mean(2),local.amax(2),local.amin(2)),1).reshape(b,c,-1)
        time = self.clock[:,None].expand(-1,k,-1).reshape(1,c,3).expand(b,-1,-1)
        # Constant affine scaling chosen from discovery runs, no statistics per bank.
        e = (energy.float()-600)/40
        f = torch.cat((pooled,time,e[...,None],counts/math.sqrt(l)),-1)
        logit = self.confidence(f).squeeze(-1).float()
        # One free coefficient for every symbol, learned through ranking only.
        extent = (counts*self.frequency).sum(-1)
        score = logit + extent - F.softplus(self.cost)*e
        return Decision(score,logit,extent,representatives(grids,energy))


def objective(result,valid):
    """A learnable preference for any valid complete answer, across distinct grids."""
    mask = result.keep
    pos = valid & mask
    neg = ~valid & mask
    mixed = pos.any(1) & neg.any(1)
    s = result.score
    # In all-negative sets the mass ratio is undefined. Substitute the full
    # denominator there and mask the term out before averaging.
    numerator = torch.where(mixed[:,None],pos,mask)
    logmass = torch.logsumexp(s.masked_fill(~mask,-torch.inf),-1)-torch.logsumexp(
                    s.masked_fill(~numerator,-torch.inf),-1)
    pairs = pos[:,:,None] & neg[:,None,:]
    margins = F.softplus(1.+s[:,None,:]-s[:,:,None])
    pair = (pairs*margins).sum((1,2))/pairs.sum((1,2)).clamp_min(1)
    def mean_mixed(loss):
        return (mixed*loss).sum()/mixed.sum().clamp_min(1)
    raw = result.valid_logit
    def equal_per_panel(loss,eligible):
        have = eligible.any(1)
        means = (loss*eligible).sum(1)/eligible.sum(1).clamp_min(1)
        return (means*have).sum()/have.sum().clamp_min(1)
    bce = .5*(equal_per_panel(F.softplus(-raw),pos)+equal_per_panel(F.softplus(raw),neg))
    metrics = torch.stack((bce,mean_mixed(pair),mean_mixed(logmass)))
    return metrics[0]+.6*metrics[1]+.35*metrics[2],metrics.detach()
