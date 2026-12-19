"""Isambard execution. Lane-major tensors throughout. No answers, IDs or grid rules."""
from dataclasses import dataclass

import torch
from torch import nn

from backbone import step, fresh
from memory import Memory
from models.losses import log_stablemax
from protocol import ARMS, CHUNK, GAP, GRADED


def prime(model):
    with torch.random.fork_rng(devices=[0]):
        for m in model.modules():
            if hasattr(m, "_ensure_verified"):
                m._ensure_verified(torch.device("cuda"), torch.bfloat16)


@dataclass
class State:
    z: torch.Tensor
    role: torch.Tensor
    carry: tuple | None

    def detach(self):
        cache = None if self.carry is None else tuple(t.detach() for t in self.carry)
        return State(self.z.detach(), self.role.detach(), cache)


@dataclass
class Result:
    state: State
    logp: torch.Tensor
    ramp: list
    convergence: torch.Tensor | None
    targets: list
    writes: list
    before: torch.Tensor | None


class Solver(nn.Module):
    def __init__(self, base, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.base, self.arm = base, arm
        if arm != "plain":
            self.memory = Memory(base.config.hidden_size, base.config.vocab_size)

    def inputs(self, tokens, k):
        return self.base.input_embeddings(tokens).repeat(k, 1, 1)

    @torch.no_grad()
    def start(self, tokens, k):
        x = self.inputs(tokens, k)
        return State(fresh(self.base, x), torch.randn(k, len(tokens), 8, device=x.device), None)

    def forward(self, tokens, state, *, mode="full", observe=False):
        k, b = state.role.shape[:2]
        if len(tokens) != b or len(state.z) != k*b:
            raise ValueError("lane packing")
        if self.arm != "exchange" and mode != "full":
            raise ValueError("interventions are for the trained exchange arm")
        if self.arm == "private":
            mode = "self"
        x = self.inputs(tokens, k)
        z, carry = state.z, state.carry
        train = self.training and torch.is_grad_enabled()
        targets, writes, moves, ramp = [], [], [], []
        before = pending = None

        def decode(z):
            logits = self.base.decode(z).unflatten(0, (k, b))
            return log_stablemax(logits.double(), -1).float()

        # Updates at 6,12,...,36. A carried segment makes its boundary update
        # at local step 0, after the previous chunk's endpoint was recorded.
        for t in range(CHUNK):
            graded = train and t >= CHUNK-GRADED
            with torch.set_grad_enabled(graded):
                if t % GAP == 0 and (t or carry is not None) and self.arm != "plain":
                    observed = decode(z)
                    if pending is not None:
                        targets.append((pending, observed))
                    if observe and t == CHUNK-GAP:
                        before = observed.detach().argmax(-1)
                    old = z.unflatten(0, (k, b))
                    new, carry, forecast, gate = self.memory(
                        old, x.unflatten(0, (k, b)), observed.exp(), state.role, carry, mode)
                    if graded or observe:
                        writes.append((new, gate, (new.detach().float()-old.detach().float()).square().mean().sqrt()))
                    pending = forecast if graded else None
                    z = new.flatten(0, 1)
                zn = step(self.base, z, x)
                if graded:
                    if t >= CHUNK-2:
                        moves.append((z, zn))
                    if t+1 in (32, 36, 40, 41):
                        ramp.append(decode(zn))
                z = zn
        logp = decode(z)
        if pending is not None:
            targets.append((pending, logp))
        conv = self.base.convergence_logit(moves) if train else None
        return Result(State(z, state.role, carry), logp, ramp, conv, targets, writes, before)
