"""Trajectory-conditioned coefficients for one native EBR rescue recipient."""
import math

import torch
from torch import nn


class Writer(nn.Module):
    """Keep the seven trajectories separate until a recipient queries their cells."""

    def __init__(self, d, v, shape):
        super().__init__()
        self.site = nn.Parameter(.02 * torch.randn(math.prod(shape), 32))
        self.group = nn.Parameter(.02 * torch.randn(2, 32))
        self.recipient = nn.Linear(3*d + 3*v, 32)
        self.history = nn.Linear(6*v, 32)
        self.pool = nn.Linear(32, 4)
        self.read = nn.Linear(32, 32)
        self.choose = nn.Linear(32, 32)
        self.coefficients = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 8))

    def forward(self, x, lag, z, own, donors, arm):
        b, length, _, v = own.shape
        if donors.shape != (b, 7, length, 3, v) or length != len(self.site):
            raise ValueError("expected four continued and three retry histories on the same board")
        own = own.float()
        if arm == "private":
            records = own[:, None].expand_as(donors)
        elif arm == "single":
            records = donors[:, :1].expand_as(donors)
        elif arm == "endpoint":
            records = donors[..., -1:, :].expand_as(donors)
        elif arm == "first4":
            records = torch.cat((donors[:, :4].float(), own[:, None].expand(-1,3,-1,-1,-1)), 1)
        elif arm == "full":
            records = donors
        else:
            raise ValueError("unknown history arm")
        records = records.float()
        state = self.recipient(torch.cat((x.float(), z.float(), z.float()-lag.float(), own.flatten(-2)), -1))
        state = (state + self.site).tanh()
        early, middle, late = (records - own[:, None]).unbind(-2)
        aligned = self.history(torch.cat((records.flatten(-2), late, middle-early, late-middle), -1))
        groups = torch.cat((self.group[:1].expand(4,-1),self.group[1:].expand(3,-1)))
        aligned = (aligned + self.site + groups[None,:,None]).tanh()
        # Four spatial summaries per trajectory, retrieved separately by each site.
        slots = self.pool(aligned).transpose(-1,-2).softmax(-1) @ aligned
        query = self.read(state)[:, None]
        spatial = (query @ slots.transpose(-1,-2) / math.sqrt(32)).softmax(-1) @ slots
        evidence = aligned + spatial
        weights = (self.choose(state)[:,None] * evidence).sum(-1).div(math.sqrt(32)).softmax(1)
        combined = (evidence * weights[...,None]).sum(1)
        return self.coefficients(torch.cat((state, combined),-1)).float().tanh()


class EnergyHead(nn.Module):
    """Set coeff once at step 6, clear it after step 30 (also on exceptions)."""

    def __init__(self, native, d):
        super().__init__()
        self.native = native
        self.projection = nn.Linear(d, 8, bias=False)
        self.coeff = None
        self.gain = 1.

    def forward(self, hidden):
        base = self.native(hidden)
        if self.coeff is None:
            return base
        if self.coeff.shape != (*hidden.shape[:-1], 8):
            raise ValueError("coefficients must align with the live hidden states")
        # Native features can be BF16. Keep the corrective potential in FP32.
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            projected = nn.functional.linear(hidden.float(), self.projection.weight.float()).tanh()
            residual = (self.coeff.float() * projected).sum(-1,keepdim=True)
            return base.float() + self.gain * residual / math.sqrt(8)
