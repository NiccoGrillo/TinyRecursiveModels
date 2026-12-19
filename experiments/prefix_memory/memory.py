"""Recurrent, per-position evidence exchange among persistent trajectories.

The tensor axes are lane, puzzle, position and feature. Lane zero keeps its
original solver dynamics. Lanes [s, 2s), for s = 1, 2, 4, ..., can read only
lanes [0, s). All lanes observe the same clock before any write takes place.
No labels, board geometry or token meanings enter this module.
"""
import torch
from torch import nn


def _rms(x):
    return x.square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()


class Memory(nn.Module):
    """Share summaries of private recurrent memories, without a K x K matrix."""

    hidden = 64
    heads = 4
    modes = ("full", "self", "off", "misalign", "cross")

    def __init__(self, d, v, role_dim=8):
        super().__init__()
        self.d, self.v, self.role_dim = d, v, role_dim
        h = self.hidden
        self.observe = nn.Sequential(nn.Linear(2*d + v + role_dim, h),
                                     nn.SiLU(), nn.LayerNorm(h))
        self.update = nn.Linear(2*h + v, 2*h)
        self.value = nn.Linear(h, h)
        self.weight = nn.Linear(h, self.heads)
        self.query = nn.Linear(h, self.heads)
        self.read = nn.Sequential(nn.Linear(2*h, h), nn.SiLU(), nn.LayerNorm(h))
        self.gate = nn.Linear(h, 1)
        self.write = nn.Sequential(nn.Linear(h, 32), nn.Tanh(), nn.Linear(32, d, bias=False))
        self.forecast = nn.Linear(h, v)
        nn.init.constant_(self.gate.bias, -1.0)

    def _record(self, observation, old, surprise):
        # A convex update keeps the memory bounded for arbitrarily many rounds.
        candidate, rate = self.update(torch.cat((observation, old, surprise), -1)).chunk(2, -1)
        return torch.lerp(old, candidate.tanh(), rate.sigmoid())

    def _messages(self, state):
        value = self.value(state).tanh().unflatten(-1, (self.heads, -1))
        weight = self.weight(state).sigmoid().unsqueeze(-1)
        return weight * value, weight

    @staticmethod
    def _pool(values, weights):
        # Each head also has a zero message of weight 0.1 per donor. Both
        # signal and normalization scale with width, even in the private arm.
        return values.sum(0, keepdim=True) / (weights.sum(0, keepdim=True) + .1*len(weights))

    def _incoming(self, state, mode, crossed=None):
        k = len(state)
        values, weights = self._messages(state)
        own = values / (weights + .1)
        if mode == "self" or k == 1:
            return own
        result = [own[:1]]
        s = 1
        # Sum of all prefix lengths is < 2K. Broadcast each summary to its
        # recipients only after aggregation. Never alter the sender records.
        while s < k:
            if crossed is not None and 2*s == k:
                message = self._pool(*self._messages(crossed))
            else:
                message = self._pool(values[:s], weights[:s])
            if mode == "misalign":
                message = message.roll(max(1, message.shape[2] // 3), dims=2)
            result.append(message.expand(min(s, k-s), -1, -1, -1, -1))
            s *= 2
        return torch.cat(result, dim=0)

    def forward(self, z, x, p, role, carry=None, mode="full"):
        """Return state, (private memory, next probabilities), forecast logits, gate.

        z and x are [K,B,L,d], p is [K,B,L,v] and role is [K,B,role_dim].
        Forecasts use ordinary softmax. Detaching between training segments is
        the caller's responsibility. The "off" intervention still records the
        observations but suppresses all writes to the solver.
        """
        if mode not in self.modes:
            raise ValueError(f"Unknown memory intervention {mode!r}")
        k, b, length, d = z.shape
        if (k < 1 or d != self.d or x.shape != z.shape or
                p.shape != (k, b, length, self.v) or role.shape != (k, b, self.role_dim)):
            raise ValueError("Incompatible lane, batch, position or feature dimensions")
        if mode == "cross" and k >= 4 and k & (k-1):
            raise ValueError("Crossed forecasts require a power-of-two width")

        scale = _rms(z.float())
        n = z.float() / scale
        roles = role.float().unsqueeze(2).expand(-1, -1, length, -1)
        p = p.float()
        obs = self.observe(torch.cat((n, x.float()/_rms(x.float()), p, roles), -1))
        if carry is None:
            old, surprise = torch.zeros_like(obs), torch.zeros_like(p)
        else:
            old, previous = carry
            if old.shape != obs.shape or previous.shape != p.shape:
                raise ValueError("Carry must have the same lanes and positions as the input")
            surprise = p - previous
        state = self._record(obs, old, surprise)

        # For the last group only, make a second view of its donors. Preserve
        # their actual states, roles and observations. Break only the pairing
        # of each observed outcome with its own previous forecast.
        crossed = None
        if mode == "cross" and carry is not None and k >= 4:
            s = k // 2
            crossed = self._record(obs[:s], old[:s], p[:s] - previous[:s].roll(1, dims=0))
        messages = self._incoming(state, mode, crossed)
        selected = self.query(state).sigmoid().unsqueeze(-1) * messages
        context = self.read(torch.cat((state, selected.flatten(-2)), -1))
        gate = self.gate(context).sigmoid()
        gate = torch.cat((torch.zeros_like(gate[:1]), gate[1:]), dim=0)
        if mode == "off":
            gate = torch.zeros_like(gate)

        # The forecast is made now, before the next observation. A residual
        # over a smoothed current distribution gives persistence as a starting
        # point while allowing the writer to predict substantial revisions.
        logits = (.99*p + .01/self.v).log() + self.forecast(state + gate*context).float()
        next_carry = state, logits.softmax(-1)
        if k == 1 or mode == "off":
            return z, next_carry, logits, gate

        # Project the rank-32 proposal onto each token's tangent plane.
        # Bound its RMS by one before gating and preserve the original norm.
        raw = self.write(context[1:]).float()
        base = n[1:]
        tangent = raw - base * (base * raw).mean(-1, keepdim=True)
        tangent = tangent * torch.rsqrt(1 + tangent.square().mean(-1, keepdim=True))
        changed = base + gate[1:] * tangent
        moved = (changed / _rms(changed) * scale[1:]).to(z.dtype)
        return torch.cat((z[:1], moved), dim=0), next_carry, logits, gate
