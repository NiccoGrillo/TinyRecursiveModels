"""C6. One scalar at step six controls the C5 energy correction.

The only deployment inputs are the native recipient prefix and its visible
histories. All arms use the same frozen EBR, C5 energy head and suffix.
"""
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

if __package__:
    from .c5_model import Writer as C5Writer, EnergyHead
else:
    from c5_model import Writer as C5Writer, EnergyHead

__all__ = ("Writer", "Decision", "EnergyHead", "openness")


@dataclass(frozen=True)
class Decision:
    coeff: torch.Tensor       # [B, L, 8] passed to c5_roll.suffix
    raw: torch.Tensor         # same field before the scalar gate
    gate: torch.Tensor        # [B] applied correction multiplier
    logit: Optional[torch.Tensor]  # no predictor run in the ungated control


def openness(logit):
    """Exact no-write and full-write regions, identical during fit and inference."""
    return ((logit.float().sigmoid() - .1) / .8).clamp(0., 1.)


class Gate(nn.Module):
    """Estimate whether to intervene using only the evidence available now."""

    def __init__(self, vocab):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(15 * vocab + 8, 32), nn.SiLU())
        self.where = nn.Linear(32, 1, bias=False)
        self.output = nn.Linear(64, 1)
        nn.init.zeros_(self.output.bias)

    def forward(self, own, visible, raw):
        # Two checkpoint groups. Within a group keep both the mean prediction
        # and its dispersion at each site and time. No slot-order features.
        parts = [own.float().flatten(-2), raw.detach()]
        for records in (visible[:, :4], visible[:, 4:]):
            avg = records.mean(1)
            variance = (records - avg[:, None]).square().mean(1)
            parts.extend((avg.flatten(-2), variance.flatten(-2)))
        sites = self.embed(torch.cat(parts, -1))
        focus = self.where(sites).float().softmax(1)
        pooled = torch.cat((sites.mean(1), (focus * sites).sum(1)), -1)
        return self.output(pooled).float().squeeze(-1)


class Writer(C5Writer):
    """One shared evidence mask for the correction and the decision to use it."""

    def __init__(self, d, v, shape):
        super().__init__(d, v, shape)
        self.gate = Gate(v)

    @staticmethod
    def _visible(own, donors, arm):
        b, length, _, v = own.shape
        if donors.shape != (b, 7, length, 3, v):
            raise ValueError("seven aligned histories required")
        # Replace evidence before *either* branch sees it. In particular there
        # is no hidden agreement statistic available to the private specialist.
        if arm in ("private", "hide"):
            return own.float()[:, None].expand_as(donors)
        if arm == "first4":
            return torch.cat((donors[:, :4].float(),
                              own.float()[:, None].expand(-1, 3, -1, -1, -1)), 1)
        if arm == "single":
            return donors[:, :1].float().expand_as(donors)
        if arm == "endpoint":
            return donors[..., -1:, :].float().expand_as(donors)
        if arm in ("full", "ungated"):
            return donors.float()
        raise ValueError("unknown C6 evidence arm")

    def decide(self, x, lag, z, own, donors, arm):
        visible = self._visible(own, donors, arm)
        raw = super().forward(x, lag, z, own, visible, "full")
        if arm == "ungated":
            return Decision(raw, raw, raw.new_ones(len(raw)), None)
        logit = self.gate(own, visible, raw)
        gate = openness(logit)
        return Decision(raw * gate[:, None, None], raw, gate, logit)

    def forward(self, x, lag, z, own, donors, arm):
        return self.decide(x, lag, z, own, donors, arm).coeff
