"""Frozen TRM candidates and two supervised selection rules. No answer input."""
from dataclasses import dataclass

import torch
from torch import nn

from ..answer_archive.reader import Decision, Reader, representatives


CLOCKS = (6, 10, 14)
WORK = max(CLOCKS) + 2 * 2 * len(CLOCKS)


@dataclass
class Panel:
    x: torch.Tensor       # B x 81, 1 means blank
    grids: torch.Tensor   # B x 9 x 81
    features: torch.Tensor  # B x 9 x 3: mean and minimum confidence, halt logit

    def rows(self, idx):
        return Panel(*(v[idx] for v in (self.x, self.grids, self.features)))

    @property
    def energy(self):
        # Preserves the reader's original input scaling. High confidence wins at init.
        return 600. + 400. * (1. - self.features[..., 0])

    def renamed(self, perm):
        rows = torch.arange(len(self.x), device=self.x.device)
        return Panel(perm[rows[:, None], self.x.long()],
                     perm[rows[:, None, None], self.grids.long()], self.features)


def probabilities(logits):
    z = logits.float()
    u = torch.where(z >= 0, 1. + z, (1. - z.clamp_max(0)).reciprocal())
    return u / u.sum(-1, keepdim=True)


def branch(x, p):
    vals, symbols = p[..., 2:].topk(2, dim=-1)
    gap = (vals[..., 0]-vals[..., 1]).masked_fill(x != 1, torch.inf)
    pos = gap.argmin(1)
    row = torch.arange(len(x), device=x.device)
    pair = symbols[row, pos]+2
    for i in range(2):
        yield x.scatter(1, pos[:, None], pair[:, i:i+1].to(x.dtype))


def inputs(x):
    return dict(inputs=x.int(), puzzle_identifiers=x.new_zeros(len(x), dtype=torch.int32))


@torch.no_grad()
def generate(model, x, serial=False):
    """Fork the same state twice. Remove the temporary symbol before reading either grid."""
    b = inputs(x)
    state = model.initial(b)
    missing = x == 1
    grids, features, controls = [], [], {}

    def record(s, z, p):
        grids.append(z.argmax(-1).byte())
        highest = p.amax(-1)
        features.append(torch.stack(((highest*missing).sum(1)/missing.sum(1),
                                     highest.masked_fill(~missing, 1.).amin(1),
                                     model.q_logit(s)), 1))

    for step in range(1, WORK+1 if serial else max(CLOCKS)+1):
        state, logits = model.step(state, b)
        if step in CLOCKS:
            p = probabilities(logits)
            record(state, logits, p)
            for altered in branch(x, p):
                child, _ = model.step(state, inputs(altered))
                child, z = model.step(child, b)
                record(child, z, probabilities(z))
        if serial and step in (model.config.halt_max_steps, WORK):
            controls[step] = logits.argmax(-1).byte()
    return Panel(x, torch.stack(grids, 1), torch.stack(features, 1)), controls


def baselines(p):
    avg, lo, q = p.features.unbind(-1)
    bank = p.grids
    # Intact board with maximum frequency. Ties use mean confidence, then time.
    votes = (bank[:, :, None] == bank[:, None, :]).all(-1).sum(-1)
    return dict(mean=avg.argmax(1), minimum=lo.argmax(1), halt=q.argmax(1),
                vote=(votes.float()+.5*avg).argmax(1),
                last=torch.full_like(q[:, 0], 6, dtype=torch.long))


class Grid(nn.Module):
    def __init__(self):
        super().__init__()
        self.reader = Reader("private", symbols=11, shape=(9, 9))

    def forward(self, p):
        return self.reader(p.x, p.grids, p.energy)


class Scalar(nn.Module):
    """Matched labels and ranking loss. Receives no image or digit identities."""
    def __init__(self):
        super().__init__()
        self.register_buffer("time", torch.eye(3).repeat_interleave(3, dim=0))
        self.net = nn.Sequential(nn.Linear(6, 64), nn.SiLU(), nn.Linear(64, 64),
                                 nn.SiLU(), nn.Linear(64, 1))

    def forward(self, p):
        avg, lo, halt = p.features.unbind(-1)
        scalars = torch.stack((10*(1-avg), 1-lo, halt/10), dim=-1)
        logit = self.net(torch.cat((scalars, self.time.expand(len(p.x), -1, -1)), -1))
        z = logit.squeeze(-1).float()
        return Decision(z, z, torch.zeros_like(z), representatives(p.grids, p.energy))
