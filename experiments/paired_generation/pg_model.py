"""Sparse choice of a spatial initialization for a fresh reasoning attempt.

All arrays here are batch-major. The encoder has no answer, energy, search,
correctness or verification input. Only aligned categorical histories enter
from the earlier attempts. The number of recipients is independent of the
parameter count.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from ..conditional_paths.proposal import Block, phases, unit
else:
    from proposal import Block, phases, unit


ARMS = ("paired", "single", "none")
MODES = ("policy", "both", "left", "right", "none", "reverse", "displace")
STEPS, BATCH, ROLES, ACTIONS = 8000, 4, 16, 4
RADIUS = .60
PEAK, WARM, EMA = .00035, 400, .995
CHECKS = (250, 2000, 4000, 6000, 8000)


def rate(t):
    a = min(1., t/WARM)
    b = max(0., t-WARM)/(STEPS-WARM)
    return PEAK*a*(.1+.9*(1+math.cos(math.pi*b))/2)


def plan(valid, seed, steps=STEPS):
    """Uniform over source failures, mixed panels and the full training split."""
    hit = valid.cpu()
    groups = [(~hit.any(1)).nonzero().flatten(), (hit.any(1) & ~hit.all(1)).nonzero().flatten(),
              torch.arange(len(hit))]
    if not all(len(g) for g in groups):
        raise ValueError("empty sampling group")
    rng = torch.Generator().manual_seed(seed+913728)
    for t in range(1, steps+1):
        yield t, torch.cat([g[torch.randint(len(g), (n,), generator=rng)]
                            for g, n in zip(groups, (2, 1, 1), strict=True)])


def cycle(order):
    """Each donor occurs once in each position of a randomly ordered cycle."""
    if order.ndim != 2 or order.shape[1] < 2:
        raise ValueError("two or more sources required")
    return torch.stack((order, order.roll(-1, dims=1)), -1)


def sources(record, edges, arm, mode, dropout):
    """The one-source condition feeds a duplicate through both projections.

    Dropout values are independent uniforms, one per recipient. The paired
    condition trains with left only, right only and neither 10% each. The
    single-source condition uses left only, with the same 10% total removal.
    """
    if arm not in ARMS or mode not in MODES:
        raise ValueError("unknown source policy")
    if arm != "paired" and mode != "policy":
        raise ValueError("interventions are for the trained paired model")
    if dropout is not None and mode != "policy":
        raise ValueError("dropout and explicit intervention are exclusive")
    b = torch.arange(len(record), device=record.device)[:, None]
    left = record[b, edges[..., 0]].float()
    right = record[b, edges[..., 1]].float()
    if mode == "reverse":
        left, right = right, left
    if mode == "displace":
        right = right.roll(max(1, right.shape[2]//3), dims=2)
    if mode == "left" or arm == "single":
        right = left
    if mode == "right":
        left = right
    if mode == "none" or arm == "none":
        return torch.zeros_like(left), torch.zeros_like(right)
    if dropout is not None:
        u = dropout[..., None, None, None]
        a = torch.where(u < .1, 0., torch.where(u < .2, right, left))
        b = torch.where(u < .1, 0., torch.where((u >= .2) & (u < .3), left, right))
        return a, b
    return left, right


@dataclass
class Proposal:
    z: torch.Tensor           # [B,K,L,D], same dtype as the unmodified start
    logits: torch.Tensor      # [B,K,A]
    action: torch.Tensor      # [B,K]
    strength: torch.Tensor    # [B,K,L,1], intended RMS per token before casting


def tangent_start(fresh, direction, weight):
    """Identical RMS displacement per board, independent of donor count.

    The native solver normalizes each location before taking a step. An
    orthogonal displacement changes its direction. Spatial strength remains
    learned but cannot vanish globally or increase with the number of sources.
    """
    n = unit(fresh)
    tangent = direction - n*(n*direction).mean(-1, keepdim=True)
    scales = .25 + weight.sigmoid()
    amplitude = RADIUS*scales*torch.rsqrt(scales.square().mean(-2, keepdim=True))
    changed = fresh.float() + amplitude*unit(tangent)
    return changed.to(fresh.dtype), amplitude


class Generator(nn.Module):
    def __init__(self, d, v, shape, width=96, rank=24):
        super().__init__()
        self.shape, self.d, self.v = tuple(shape), d, v
        rot = phases(shape, width//4)
        self.register_buffer("cos", rot.cos(), persistent=False)
        self.register_buffer("sin", rot.sin(), persistent=False)
        self.project = nn.Linear(d, 48, bias=False)
        self.private = nn.Sequential(nn.Linear(2*48+ROLES, width), nn.SiLU(), nn.LayerNorm(width))
        # A learned input-and-noise prior keeps the entire source encoder
        # trainable even when the arm has no old records.
        self.prior = nn.Linear(width, 3*v)
        self.observe = nn.Sequential(nn.Linear(3*v, 48), nn.SiLU(), nn.LayerNorm(48))
        self.combine = nn.Linear(width+96, width)
        self.blocks = nn.ModuleList([Block(width), Block(width)])
        self.norm = nn.LayerNorm(width)
        self.salience = nn.Linear(width, 1)
        self.route = nn.Linear(2*width, ACTIONS)
        self.fields = nn.Linear(width, ACTIONS*(rank+1))
        self.write = nn.Linear(rank, d, bias=False)

    def forward(self, x, fresh, record, edges, roles, arm, mode="policy",
                dropout=None, draw=None):
        """Return one coherent spatial action per recipient.

        draw is a uniform random tensor [B,K] during training. Omit it for
        deterministic greedy deployment with the same sampled initial states.
        """
        b, k, length, d = fresh.shape
        if (d != self.d or length != math.prod(self.shape) or x.shape != (b, length, d)
                or record.ndim != 5 or record.shape[0] != b or record.shape[2:] != (length, 3, self.v)
                or edges.shape != (b, k, 2) or roles.shape != (b, k, ROLES)):
            raise ValueError("inconsistent puzzle, source or recipient shape")
        for u in (dropout, draw):
            if u is not None and u.shape != (b, k):
                raise ValueError("one random variate per attempted answer required")
        own = torch.cat((self.project(unit(x))[:, None].expand(-1, k, -1, -1),
                         self.project(unit(fresh)), roles[:, :, None].expand(-1, -1, length, -1)), -1)
        private = self.private(own)
        prior = self.prior(private)
        a, c = sources(record, edges, arm, mode, dropout)

        def encode(t):
            p, q, r = t.unbind(-2)
            return self.observe(prior + torch.cat((r, q-p, r-q), -1))
        left, right = encode(a), encode(c)
        # The product permits cross-source interactions. This representation
        # is symmetric even when the two input histories are very different.
        h = self.combine(torch.cat((private, (left+right)*.5, left*right), -1))
        h = h.flatten(0, 1)
        for block in self.blocks:
            h = block(h, self.cos, self.sin)
        h = self.norm(h).unflatten(0, (b, k))
        focus = self.salience(h).softmax(-2)
        logits = self.route(torch.cat(((focus*h).sum(-2), h.mean(-2)), -1)).float()
        if draw is None:
            action = logits.argmax(-1)
        else:
            cdf = logits.detach().softmax(-1).cumsum(-1)
            action = (draw[..., None] >= cdf[..., :-1]).sum(-1)
        fields = self.fields(h).unflatten(-1, (ACTIONS, -1))
        ix = action[..., None, None, None].expand(-1, -1, length, 1, fields.shape[-1])
        selected = fields.gather(-2, ix).squeeze(-2)
        direction = self.write(selected[..., 1:].tanh()).float()
        z, strength = tangent_start(fresh, direction, selected[..., :1].float())
        return Proposal(z, logits, action, strength)


def switches(k, device):
    """Full deployment, k single-worker untreated replacements, all untreated."""
    eye = torch.eye(k, dtype=torch.bool, device=device)
    return torch.cat((torch.ones_like(eye[:1]), ~eye, torch.zeros_like(eye[:1])))


def policy_loss(logits, action, utility):
    """Paired action credit. Each baseline is independent of its own action."""
    k = logits.shape[1]
    if utility.shape != (len(logits), k+2):
        raise ValueError("expected full, leave-one-out and ordinary panels")
    advantage = (utility[:, :1] - utility[:, 1:k+1]).detach()
    logp = logits.log_softmax(-1).gather(-1, action[..., None]).squeeze(-1)
    return -(logp*advantage).sum(1).mean(), advantage
