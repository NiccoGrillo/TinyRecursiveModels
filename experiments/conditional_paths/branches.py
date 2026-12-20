"""Frozen energy reasoner with one episodic proposal per 42 native steps.

No target or verifier enters this file. A and B are packed as [pair, puzzle,
position, hidden]. A always does ordinary descent. B can read A during a
single decision. Training can request a same-noise untreated tail.
"""
from dataclasses import dataclass
from pathlib import Path
import json

import torch
from torch import nn

from backbone import released, checked, WEIGHTS, fresh, step, energy
from models.losses import log_stablemax
from proposal import Controller, Seen, DecoderUpdate, replay_value

SEEDS = {
    17: ("9643692", "d9ed5b1bd6d9008b6b66fff7660fd11a3716da3739f0b92f071d0b68de16ff09"),
    53: ("9648455", "f241d33f07ce3deb8256c4548a0ab273223844fbabcbe6c438c2de189225d577"),
}
ARMS = ("peer","temporal")
CHUNK, FORK, WRITE = 42, 30, 3


def load_base(data, seed):
    job, sha = SEEDS[seed]
    root = Path(data)/job
    base = released(data)
    ckpt = checked(root/"ema_12000.pt",sha)
    obj = torch.load(ckpt, map_location="cpu", weights_only=True)
    done = json.loads((root/"done.json").read_text())
    cfg = json.loads((root/"config.json").read_text())
    if (obj["seed"] != seed or obj["arm"] != "plain" or obj["step"] != 12000 or
            cfg["base"] != json.loads(json.dumps(base.config.model_dump())) or
            json.loads(json.dumps(obj["config"])) != cfg or cfg["release"] != WEIGHTS or
            done["ema_sha"] != sha or done["schedule_sha"] != obj["schedule_sha"]):
        raise ValueError("plain checkpoint mismatch")
    if not all(name.startswith("base.") for name in obj["ema"]):
        raise ValueError("unexpected trained component")
    base.load_state_dict({k.removeprefix("base."):p for k,p in obj["ema"].items()}, strict=True)
    return base.requires_grad_(False)


def prime(model):
    with torch.random.fork_rng(devices=[0]):
        for m in model.modules():
            if hasattr(m, "_ensure_verified"):
                m._ensure_verified(torch.device("cuda"), torch.bfloat16)


@dataclass
class State:
    z: torch.Tensor     # [2, pairs, batch, length, hidden], first group native
    role: torch.Tensor  # [pairs, batch, 16]
    history: torch.Tensor | None = None


@dataclass
class End:
    logp: torch.Tensor
    energy: torch.Tensor

    def grid(self):
        return self.logp.detach().argmax(-1)


@dataclass
class Segment:
    state: State
    native: End
    acted: End      # forced edit during training, deployed action during inference
    shadow: End | None
    proposal: object
    take: torch.Tensor
    before: torch.Tensor
    immediate: torch.Tensor | None
    change: torch.Tensor | None


class Branches(nn.Module):
    def __init__(self, base, arm):
        super().__init__()
        if arm not in ARMS or any(p.requires_grad for p in base.parameters()):
            raise ValueError("need a frozen solver and a registered arm")
        self.base, self.arm = base,arm
        cfg = base.config
        if (cfg.attn_backend != "fused" or cfg.attn_nograd_backend != "fused" or
                cfg.rope_impl != "fused" or cfg.energy_compile or cfg.descent_wrapper_compile):
            raise ValueError("the frozen solver needs both verified fused tiers")
        for m in base.modules():
            if hasattr(m, "graded_backend"):
                if m.graded_backend != m.nograd_backend or not m.graded_backend.second_order:
                    raise ValueError("must have identical second-order attention")
        self.controller = Controller(cfg.hidden_size,cfg.vocab_size,(cfg.board_height,cfg.board_width))
        self.update = DecoderUpdate(base.lm_head.weight)

    @torch.no_grad()
    def start(self,tokens,k):
        if k<2 or k & (k-1):
            raise ValueError("expected 2, 4, 8, ... trajectories")
        r,n = k//2,len(tokens)
        x = self.base.input_embeddings(tokens).repeat(k,1,1)
        z = fresh(self.base,x).unflatten(0,(2,r,n))
        return State(z,torch.randn(r,n,16,device=x.device))

    def read(self,z):
        scores = self.base.decode(z.flatten(0,1))
        return log_stablemax(scores.double(),-1).float().unflatten(0,z.shape[:2])

    def endpoint(self,z,x):
        with torch.no_grad():
            e = energy(self.base,z.flatten(0,1),x).reshape(z.shape[:2])
        return End(self.read(z),e)

    def advance(self,z,x,eps):
        # BF16 energy gradients can round differently with create_graph=True.
        # All outcomes and carry use the inference kernel, even during training.
        # At exactly that input and noise, also build the native differentiable
        # microstep for its local Jacobian. Never continue from its rounded value.
        flat, noise = z.flatten(0,1), eps.flatten(0,1)
        with torch.no_grad():
            native = step(self.base,flat,x,noise)
        if not torch.is_grad_enabled():
            return native.view_as(z)
        differentiable = step(self.base,flat,x,noise)
        if not differentiable.requires_grad:
            raise RuntimeError("no gradient path to the challenger")
        return replay_value(native,differentiable).view_as(z)

    @torch.no_grad()
    def observe(self,tokens,state):
        z = state.z
        r,n = z.shape[1:3]
        if len(tokens) != n:
            raise ValueError("mismatched batch")
        x = self.base.input_embeddings(tokens).repeat(r,1,1)
        both = torch.cat((x,x))
        stored = []
        z = z.flatten(0,2)
        for t in range(1,FORK+1):
            z = step(self.base,z,both)
            if t in (18,24,30):
                stored.append(z.unflatten(0,(2,r,n)))
        def inputs(side):
            h = [snapshot[side] for snapshot in stored]
            return Seen(*(self.read(s).exp() for s in h), *h)
        return x,inputs(0),inputs(1)

    def forward(self,tokens,state,*,paired=False,mode="policy",inspect=False):
        if mode not in ("policy","always","never","cross","displace","temporal"):
            raise ValueError(mode)
        if paired and (not self.training or mode != "policy"):
            raise ValueError("paired counterfactuals are for training only")
        if self.arm != "peer" and mode in ("cross","displace"):
            raise ValueError("only a peer model has paired donors")
        x,a,b = self.observe(tokens,state)
        r,n = state.role.shape[:2]
        read = self.arm if mode in ("policy","always","never") else mode
        op = self.controller(x.unflatten(0,(r,n)),a,b,state.role,state.history,read)
        # Decide before any future noise, label, energy or estimated benefit is observed.
        take = op.use.detach() >= 0
        if mode in ("always","never"):
            take = torch.full_like(take,mode=="always")
        zg,za,baseline = b.z30,a.z30,b.z30 if paired else None
        q,amount = op.q,op.strength
        immediate = change = None
        for t in range(CHUNK-FORK):
            with torch.no_grad():
                eps_a,eps_b = .4*torch.randn_like(za), .4*torch.randn_like(zg)
                za = self.advance(za,x,eps_a)
                if paired:
                    baseline = self.advance(baseline,x,eps_b)
            if t < WRITE:
                edited = self.update(zg,q,amount)
                if t == 0 and inspect:
                    immediate = self.read(edited.detach()).argmax(-1)
                    change = edited.detach().float()-zg.detach().float()
                zg = edited if paired else torch.where(take[...,None,None],edited,zg)
            zg = self.advance(zg,x,eps_b)
        good = self.endpoint(za,x)
        acted = self.endpoint(zg,x)
        shadow = self.endpoint(baseline,x) if paired else None
        # The next segment sees only the chosen state and observations. Even the
        # training policy never learns the result of the other action as input.
        with torch.no_grad():
            move = take[...,None,None]
            live = torch.where(move,zg,baseline) if paired else zg
            now = torch.where(move,acted.logp,shadow.logp) if paired else acted.logp
            history = torch.cat((b.now,q,now.exp()-b.now,amount*move),-1)
            carry = State(torch.stack((za,live)),state.role,history)
        return Segment(carry,good,acted,shadow,op,take,b.now.argmax(-1),immediate,change)
