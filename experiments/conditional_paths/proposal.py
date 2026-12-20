"""Token-level conditional proposals. No task rules or labels in the model.

All features are [pair, example, position, channel]. Native workers can
influence challengers only at the observed time, never in the reverse direction.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


def replay_value(native, differentiable):
    """Use only the inference value, and the same-input training derivative."""
    if native.requires_grad or native.shape != differentiable.shape or native.dtype != differentiable.dtype:
        raise ValueError("expected matched replay")
    return native + (differentiable - differentiable.detach())


def unit(x):
    y = x.float()
    return y * torch.rsqrt(y.square().mean(-1, keepdim=True).clamp_min(1e-12))


def phases(shape, width):
    """Factorized rotary phases for an arbitrary rectangular token lattice."""
    assert width % (2*len(shape)) == 0
    size = width//(2*len(shape))
    frequency = 10000. ** (-torch.arange(size, dtype=torch.float)/size)
    coordinates = torch.cartesian_prod(*[torch.arange(n) for n in shape]).reshape(-1,len(shape))
    return (coordinates.float()[:,:,None]*frequency).flatten(1)[None,None]


def rotate(x, c, s):
    a,b = x.chunk(2,-1)
    return torch.cat((a*c-b*s,b*c+a*s),-1)


class Block(nn.Module):
    def __init__(self, h, heads=4):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Sequential(nn.LayerNorm(h), nn.Linear(h,3*h,bias=False))
        self.mix = nn.Linear(h,h,bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(h),nn.Linear(h,3*h),nn.SiLU(),nn.Linear(3*h,h))

    def forward(self, x, c, s):
        q,k,v = self.qkv(x).unflatten(-1,(3,self.heads,-1)).permute(2,0,3,1,4).unbind()
        q,k = rotate(q,c,s), rotate(k,c,s)
        dtype = torch.bfloat16 if x.is_cuda else x.dtype
        context = F.scaled_dot_product_attention(q.to(dtype), k.to(dtype), v.to(dtype))
        x = x + self.mix(context.transpose(1,2).flatten(2).to(x.dtype))
        return x + self.ff(x)


def prefix_stats(p):
    """Pair j reads natives up to the next power of two ≥ j+1.

    Group endpoints 1,2,4,8,… mean doubling never adds new donors to an
    earlier recipient. Total number of rows reduced is 2*R−1 for R pairs.
    """
    r = len(p)
    if r < 1 or r & (r-1):
        raise ValueError("use a power of two pairs")
    start = 0
    blocks = []
    for i in range(r.bit_length()):
        end = 2**i
        var,mean = torch.var_mean(p[:end],0,correction=0,keepdim=True)
        blocks.append(torch.cat((mean,var),-1).expand(end-start,-1,-1,-1))
        start = end
    return torch.cat(blocks,0)


@dataclass
class Seen:
    early: torch.Tensor     # probabilities at 18
    previous: torch.Tensor  # probabilities at 24
    now: torch.Tensor       # probabilities at 30
    z18: torch.Tensor
    z24: torch.Tensor
    z30: torch.Tensor


@dataclass
class Proposal:
    replace: torch.Tensor   # categorical logits
    edit: torch.Tensor      # position-level logits
    use: torch.Tensor       # whole-proposal logit, before either recovery tail

    @property
    def q(self):
        return self.replace.softmax(-1)

    @property
    def strength(self):
        return self.edit.sigmoid()


class Controller(nn.Module):
    """Two attention layers connect distant positions within one trajectory."""
    def __init__(self, d, v, shape, h=128):
        super().__init__()
        a = phases(shape,h//4)
        self.register_buffer("cos",a.cos(),persistent=False)
        self.register_buffer("sin",a.sin(),persistent=False)
        self.encode = nn.Sequential(nn.Linear(d,64,bias=False),nn.LayerNorm(64))
        self.context = nn.Linear(4*64 + 10*v + 1 + 16,h)
        self.blocks = nn.ModuleList([Block(h),Block(h)])
        self.norm = nn.LayerNorm(h)
        self.answer = nn.Linear(h,v)
        self.edit = nn.Linear(h,1)
        self.pool = nn.Linear(h,1,bias=False)
        self.decide = nn.Sequential(nn.Linear(2*h,h),nn.SiLU(),nn.Linear(h,1))
        nn.init.constant_(self.edit.bias,-3.)
        nn.init.constant_(self.decide[-1].bias,0.1)

    def forward(self, x, a, b, role, history=None, mode="peer"):
        r,n,length,v = b.now.shape
        own = self.encode(unit(b.z30))
        lag = self.encode(unit(b.z24))
        if mode == "temporal":
            # Use real earlier observations. No information from A enters.
            other, paired, past = self.encode(unit(b.z18)), b.previous, b.early
            var,mean = torch.var_mean(torch.stack((b.early,b.previous,b.now)),0,correction=0)
        elif mode in ("peer","cross","displace"):
            other, paired, past = self.encode(unit(a.z30)), a.now, a.previous
            mean,var = prefix_stats(paired).chunk(2,-1)
            if mode == "cross":
                past = past.roll(1,dims=0)
            elif mode == "displace":
                other,paired,past,mean,var = (w.roll(length//3,2) for w in (other,paired,past,mean,var))
        else:
            raise ValueError(mode)
        if history is None:
            history = b.now.new_zeros((r,n,length,3*v+1))
        features = torch.cat((self.encode(unit(x)), own, own-lag, other-own,
                              b.now, b.now-b.previous, b.previous-b.early,
                              paired-b.now, paired-past, mean-b.now, var,
                              role.unsqueeze(2).expand(-1,-1,length,-1), history),-1)
        t = self.context(features.flatten(0,1))
        for layer in self.blocks:
            t = layer(t,self.cos,self.sin)
        t = self.norm(t).unflatten(0,(r,n))
        edit = self.edit(t)
        # One decision per complete attempt, based on likely trouble and global context.
        weight = (self.pool(t)+F.logsigmoid(edit.detach())).softmax(2)
        query = torch.cat(((weight*t).sum(2), t.mean(2)),-1)
        return Proposal(self.answer(t),edit,self.decide(query).squeeze(-1))


class DecoderUpdate(nn.Module):
    """Shift the decoder row space along a proposed distribution for three steps."""
    def __init__(self, decoder):
        super().__init__()
        w = decoder.detach().double()
        # This is fixed for the duration of a run.
        if int(torch.linalg.matrix_rank(w)) != len(w):
            raise ValueError("decoder must have full row rank")
        reverse = torch.linalg.pinv(w).T
        self.register_buffer("w",w.float(),persistent=False)
        self.register_buffer("reverse",reverse.float(),persistent=False)

    def forward(self,z,q,amount):
        r = unit(z)
        scores = F.linear(r,self.w)
        v = scores.size(-1)
        center = scores.mean(-1,keepdim=True)
        spread = (scores-center).norm(dim=-1,keepdim=True).clamp_min(1.e-3)
        desired = center + spread*(q-1./v)/math.sqrt(1.-1./v)
        delta = (desired-scores) @ self.reverse
        # The correction before rescaling is the minimum-norm logit shift.
        changed = unit(r+amount*delta) * z.float().square().mean(-1,keepdim=True).sqrt()
        return changed.to(z.dtype)
