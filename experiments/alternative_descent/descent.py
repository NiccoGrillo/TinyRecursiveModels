"""Learned interventions and recurrent exchange inside an EBR solver.

All tensors use (batch, position, feature). Only the two descent steps of a
fork see a packed (lane * batch, position, feature) tensor. The solver has
no target argument, no path routine, and no puzzle-specific token IDs.
"""
import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from backbone import step, advance
from models.losses import log_stablemax as native_log


def log_stablemax(x, dim):
    # Match the released loss precision at the branch x = 1.
    return native_log(x.double(), dim).float()

ARMS = ('opposed', 'width', 'serial')
PREFIX, PRIVATE, ROUNDS, RECOVER = 27, 2, 2, 3
GRADED = 3 * PRIVATE * ROUNDS + RECOVER
WORK = PREFIX + GRADED


def rms(x):
    return x.float().square().mean(-1, keepdim=True).clamp_min(1e-10).sqrt()


def norm(x):
    return x.float() / rms(x)


def remove_parallel(x, axis):
    return x - (x * axis).sum(-1, keepdim=True) * axis


def paired_noise(like):
    # The noise API takes the actual additive perturbation.
    return (0.4 * torch.randn_like(like)).repeat(3, 1, 1)


def d4(rows):
    side = math.isqrt(rows.size(1))
    v = rows.reshape(len(rows), side, side)
    return torch.cat([a.rot90(k, (1, 2)).flatten(1) for a in (v, v.flip(2)) for k in range(4)])


@dataclass
class Trace:
    mask: torch.Tensor
    gates: torch.Tensor
    proposed: torch.Tensor
    released: torch.Tensor
    written: torch.Tensor
    write_rms: torch.Tensor
    forced: torch.Tensor | None = None


class Exchange(nn.Module):
    """Use one board query to choose a soft set, then read the two responses."""
    def __init__(self, d, v, h=64):
        super().__init__()
        self.propose = nn.Sequential(nn.Linear(2*d+v, h), nn.SiLU(), nn.LayerNorm(h))
        self.priority = nn.Linear(h, 1)
        self.query = nn.Linear(h, h)
        self.axes = nn.Linear(h, d)
        self.size = nn.Linear(h, 1)
        self.read = nn.Sequential(nn.Linear(4*d+2*v+2, h), nn.SiLU(), nn.LayerNorm(h))
        self.vote = nn.Linear(h, 1)
        self.write = nn.Linear(h, d, bias=False)
        self.accept = nn.Linear(h, 1)
        nn.init.constant_(self.accept.bias, -0.5)
        nn.init.normal_(self.write.weight, std=0.005)

    def fork(self, model, z, x, arm):
        r = norm(z)
        logp = log_stablemax(model.decode(z).float(), -1)
        # Discrete pair identity is read from the current solver, never labels.
        # Location, intervention strength, and the axis residual are continuous.
        values, ids = logp.detach().topk(2, dim=-1)
        gap = values[..., :1] - values[..., 1:]
        f = self.propose(torch.cat((r, norm(x), logp.exp()), -1))
        potential = self.priority(f) - gap.clamp_max(6.0)
        query = self.query((potential.softmax(1) * f).sum(1, keepdim=True))
        score = potential + (query * f).sum(-1, keepdim=True) / math.sqrt(f.shape[-1])
        mask = -torch.expm1(-48.0 * score.softmax(1))
        m = 2.0 + 6.0 * self.size(f).sigmoid()
        latent = F.normalize(self.axes(f), dim=-1)
        if arm == 'opposed':
            w = model.lm_head.weight.detach()
            axis = F.normalize(w[ids[..., 0]] - w[ids[..., 1]], dim=-1)
            # Orthogonal, learned context keeps the two full proposals at opposite
            # margins while letting them change other hidden coordinates.
            center = remove_parallel(r, axis)
            delta = m * (axis + 0.5 * remove_parallel(latent, axis))
        elif arm == 'width':
            # Same planner and capacity, any learned direction, no fixed semantics.
            center = remove_parallel(r, latent)
            delta = m * latent
        else:
            raise ValueError(arm)
        plus, minus = [((r + mask * (center + sign * delta - r)) * rms(z)).to(z.dtype)
                       for sign in (1, -1)]
        return torch.cat((z, plus, minus), 0), mask, ids

    def gather(self, model, lanes, during, mask, intervention):
        neutral, a, b = lanes.chunk(3)
        released = model.decode(lanes).float().unflatten(0, (3, -1))
        transient = norm(during).unflatten(0, (3, -1))
        transient = transient - transient[0]
        if intervention == 'self':
            transient = torch.zeros_like(transient)
            a, b = neutral, neutral
        elif intervention == 'remove_a':
            transient = torch.stack((transient[0], transient[0], transient[2]))
            a = neutral
        elif intervention == 'remove_b':
            transient = torch.stack((transient[0], transient[1], transient[0]))
            b = neutral
        elif intervention == 'displace':
            # Keep the neutral state, but deliver both changes at the wrong sites.
            transient = transient.roll(137, dims=2)
            a, b = [neutral + (t-neutral).roll(137, dims=1) for t in (a, b)]
        elif intervention != 'full':
            raise ValueError(intervention)
        n = norm(neutral)
        r = torch.stack((n, norm(a), norm(b)), 0)
        # All three lanes share an evidence reader. Positions can independently
        # borrow from either lane, even when both whole-board answers fail.
        diff = r-n
        if intervention == 'full':
            p = log_stablemax(released, -1).exp()
        else:
            p = log_stablemax(model.decode(torch.cat((neutral, a, b))).float(), -1).exp()
            p = p.unflatten(0, (3, -1))
        features = torch.cat((r, diff, transient, (r-r.mean(0)), p, p-p[0], rms(diff),
                              mask.unsqueeze(0).expand(3, -1, -1, -1)), -1)
        code = self.read(features)
        votes = self.vote(code)
        gates = votes.softmax(0)
        innovation = (gates * diff).sum(0)
        summary = (gates * (code-code[0])).sum(0)
        amount = self.accept(summary).sigmoid()
        tangent = remove_parallel(innovation + self.write(summary), F.normalize(n, dim=-1))
        change = amount * tangent
        # Exact identity when no new information arrives. Preserve each token's
        # original scale instead of allowing an arbitrary change in radial energy.
        candidate = norm(n + change) * rms(neutral)
        return candidate.to(neutral.dtype), gates, released, rms(change)

    def forward(self, model, z, x, arm, intervention, observe):
        lanes, mask, ids = self.fork(model, z, x, arm)
        forced = None
        if observe:
            forced = model.decode(lanes.detach()).float().detach().unflatten(0, (3, -1))
        shared_input = x.repeat(3, 1, 1)
        # Translate the energy surface towards the proposed latent. EBR sees
        # normalized state + input in its first block. The second step restores x.
        offset = norm(lanes) - norm(z).repeat(3, 1, 1)
        conditioned = (shared_input.float() - 2.0 * offset).to(x.dtype)
        during = step(model, lanes, conditioned, paired_noise(z))
        lanes = step(model, during, shared_input, paired_noise(z))
        merged, gates, logit, size = self.gather(model, lanes, during, mask, intervention)
        trace = Trace(mask, gates, ids, logit, merged, size, forced)
        return merged, trace


class Solver(nn.Module):
    def __init__(self, base, arm):
        super().__init__()
        assert arm in ARMS
        self.base = base
        self.arm = arm
        if arm != 'serial':
            self.exchange = Exchange(base.config.hidden_size, base.config.vocab_size)

    def forward(self, tokens, state, prefix=PREFIX, intervention='full', observe=False):
        model = self.base
        x = model.input_embeddings(tokens)
        with torch.no_grad():
            z = advance(model, state, x, prefix)
        records, intermediate = [], []
        if self.arm == 'serial':
            assert intervention == 'full'
            for i in range(GRADED - RECOVER):
                z = step(model, z, x)
                if i in (5, 11) and self.training:
                    intermediate.append(model.decode(z).float())
        else:
            for i in range(ROUNDS):
                z, record = self.exchange(model, z, x, self.arm, intervention, observe)
                records.append(record)
                if self.training:
                    intermediate.append(model.decode(z).float())
        moves = []
        for i in range(RECOVER):
            out = step(model, z, x)
            moves.append((z, out))
            z = out
            if self.training and i < RECOVER-1:
                intermediate.append(model.decode(z).float())
        logits = model.decode(z).float()
        convergence = model.convergence_logit(moves[-2:]) if self.training else None
        return z, logits, records, intermediate, convergence


def nll(logits, truth):
    return -log_stablemax(logits, -1).gather(-1, truth.unsqueeze(-1)).squeeze(-1)


def objective(result, truth):
    # Labels enter only here, after the complete segment. The teacher never
    # supplies a token or a target to the next proposer.
    _, logits, traces, auxiliary, convergence = result
    endpoint = nll(logits, truth).mean()
    exact = (logits.detach().argmax(-1) == truth).all(-1).float()
    ramp = sum((i+1) * nll(v, truth).mean() for i, v in enumerate(auxiliary)) / 10
    agree = F.binary_cross_entropy_with_logits(convergence, exact)
    guide = endpoint.new_zeros(())
    for t in traces:
        y = truth.unsqueeze(0).expand(3, -1, -1)
        logtruth = -nll(t.released.detach(), y)
        benefit = torch.softmax(logtruth / 0.5, 0)
        # Zero credit when all three lanes make the same forecast.
        spread = (logtruth.amax(0)-logtruth.amin(0)).clamp(0, 1)
        kl = (benefit * (benefit.clamp_min(1e-8).log() -
                         t.gates.squeeze(-1).clamp_min(1e-8).log())).sum(0)
        guide = guide + (spread * kl).mean() / ROUNDS
    loss = endpoint + 0.5 * ramp + 0.02 * agree + 0.2 * guide
    metrics = torch.stack([loss, endpoint, exact.mean(), ramp, agree, guide]).detach()
    return loss, metrics
