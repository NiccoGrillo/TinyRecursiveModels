"""C11. Four early, spatially coordinated changes to EBR conditioning.

A generator has no reference input and no access to the reader. Predictions and
writes are indexed by symbol. Each frozen solver supplies its own two bases.
All public tensors use [maze, decoded slot, cell, feature] order.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


ARMS = ("solo", "solo_team", "peer", "peer_team")
SLOTS, STOP, STEPS, WINDOW = 4, 39, 42, 7
GAIN, CAP = .75, .20
INTS = (torch.int32, torch.int64, torch.uint8)


class Generator(nn.Module):
    """Residual convolutional network with a learned per-site allocation."""

    def __init__(self, arm, vocab=6, shape=(30, 30), width=48):
        super().__init__()
        if (arm not in ARMS or len(shape) != 2 or vocab < 3 or
                any(type(n) is not int or n < 1 for n in (*shape, width, vocab))):
            raise ValueError("invalid C11 generator")
        self.arm, self.shape, self.vocab = arm, tuple(shape), vocab
        self.peers = arm in ("peer", "peer_team")
        self.team = arm in ("solo_team", "peer_team")
        self.register_buffer("symbols", torch.eye(vocab), persistent=False)
        self.register_buffer("queries", torch.eye(SLOTS), persistent=False)
        self.stem = nn.Conv2d(3*vocab + SLOTS, width, 1)
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.GroupNorm(1, width), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=d, dilation=d, bias=False)
        ) for d in (1, 2, 4, 8, 1))
        self.head = nn.Sequential(nn.GroupNorm(1, width), nn.SiLU(),
                                  nn.Conv2d(width, 2*(vocab-1)+1, 1, bias=False))
        nn.init.normal_(self.head[-1].weight, std=.025)

    def forward(self, tokens, donors, repeat=False, uniform=False):
        if (tokens.ndim != 2 or not len(tokens) or tokens.shape[-1] != math.prod(self.shape)
                or donors.shape != (len(tokens), SLOTS, tokens.shape[-1])
                or tokens.dtype not in INTS or donors.dtype not in INTS
                or tokens.device != donors.device or type(repeat) is not bool
                or type(uniform) is not bool):
            raise ValueError("expected puzzle tokens and four aligned candidate grids")
        b, length = tokens.shape
        # The solo intervention replaces both sources of peer information by
        # exact zeros and does not index the donor symbols.
        x = self.symbols[tokens.long()][:, None].expand(-1, SLOTS, -1, -1)
        p = self.symbols[donors.long()] if self.peers else x
        mean = p.mean(1, keepdim=True)
        q = self.queries[:1].expand_as(self.queries) if repeat else self.queries
        obs = torch.cat((x, mean-x, p-mean, q[None,:,None].expand(b,-1,length,-1)), -1)
        h = self.stem(obs.reshape(b*SLOTS, *self.shape, -1).movedim(-1, 1))
        for block in self.blocks:
            h = h + block(h)
        raw = self.head(h).flatten(2).transpose(1, 2).reshape(b, SLOTS, length, -1).float()
        values = raw[..., :-1].view(b, SLOTS, length, 2, self.vocab-1).tanh()
        values = (values - values.mean(-1, keepdim=True)).flatten(-2)
        # Each site has four shares. Uniform ablation retains the same
        # pre-cap mean multiplier, conditional features and all four queries.
        logits = raw[..., -1:]
        allocation = torch.zeros_like(logits) if uniform else logits
        share = allocation.softmax(1)
        return values * (.25 + 3*share), share


@torch.no_grad()
def basis(base):
    """Frozen symbol directions with unit RMS. Exclude padding ID zero."""
    weight = base.lm_head.weight
    ids = torch.arange(1, len(weight), device=weight.device)[None]
    x = base.input_embeddings(ids)[0]
    directions = torch.cat((x, weight[1:].to(x.dtype)), 0).float()
    scale = directions.square().mean(-1, keepdim=True).sqrt()
    if not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError("degenerate symbol directions")
    return directions / scale


def project(values, directions):
    if (directions.ndim != 2 or directions.shape[0] != values.shape[-1]
            or directions.device != values.device or directions.dtype != torch.float32):
        raise ValueError("incompatible frozen symbol bases")
    u = (values @ directions.detach()) * (GAIN / math.sqrt(directions.shape[0]))
    # No unit normalization of the field. A zero proposal is exactly silent.
    return u * torch.rsqrt(1 + u.square().mean(-1, keepdim=True) / CAP**2)


def field(gen, tokens, donor_grids, basis, repeat=False, uniform=False):
    with torch.autocast(device_type=tokens.device.type, enabled=False):
        values, _ = gen(tokens, donor_grids, repeat=repeat, uniform=uniform)
        return project(values, basis)


def adjust(x, delta):
    if (delta.shape != x.shape or x.device != delta.device or
            delta.dtype != torch.float32 or not x.is_floating_point()):
        raise ValueError("adjustment must match solver inputs")
    return (x.float() + delta).to(x.dtype)
