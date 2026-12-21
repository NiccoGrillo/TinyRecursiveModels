"""Experimental, solver-independent revision of categorical proposals.

The interface has no solver state, ranking score, answer key or task verifier.
Each input must already be in the same position and symbol frame. See REVISION.md.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Proposals:
    tokens: torch.Tensor       # [batch, position], aligned vocabulary
    probability: torch.Tensor  # [batch, attempt, time, position, symbol]
    time: torch.Tensor         # [time], shared fraction of a fixed inference budget

    def __post_init__(self):
        p, t, x = self.probability, self.time, self.tokens
        if p.ndim != 5 or min(p.shape) < 1 or p.shape[-1] < 2:
            raise ValueError("expected nonempty [B,K,T,L,V] and at least two categories")
        b, _, steps, length, vocab = p.shape
        if x.shape != (b,length) or t.shape != (steps,) or len({v.device for v in (x,p,t)}) != 1:
            raise ValueError("misaligned input, probability or clock")
        if x.dtype not in (torch.int32, torch.int64, torch.uint8) or x.min() < 0 or x.max() >= vocab:
            raise ValueError("input tokens must be in the common vocabulary")
        if (not t.is_floating_point() or not torch.isfinite(t).all() or t.min() < 0 or t.max() > 1
                or not (t[1:] > t[:-1]).all()):
            raise ValueError("time must increase strictly within [0,1]")
        if (not p.is_floating_point() or not torch.isfinite(p).all() or p.min() < 0
                or (p.float().sum(-1)-1).abs().max() > 1e-4):
            raise ValueError("provide finite normalized categorical probabilities")

    @classmethod
    def from_ids(cls, tokens, grids, time, vocab):
        """Use for the information-matched comparison when any solver exposes only grids."""
        if grids.ndim != 4 or grids.dtype not in (torch.int32, torch.int64, torch.uint8):
            raise ValueError("expected integer [B,K,T,L] grids")
        return cls(tokens, F.one_hot(grids.long(), vocab).float(), time)


@dataclass(frozen=True)
class Candidates:
    """Intact proposals for a separate, frozen, candidate-local reader."""
    tokens: torch.Tensor  # [B,L]
    grids: torch.Tensor   # [B,K*T (+ K),L], attempt-major originals, then one edit per attempt
    time: torch.Tensor    # [K*T (+ K)], same clock for an edit and its anchor

    def scores(self, reader):
        """Only (input, proposed tokens, normalized time) reach the reader.

        The reader must be pointwise across its batch axis. No batch normalization
        with current-batch statistics, origin tags, peer inputs or revision scores.
        """
        b, count, _ = self.grids.shape
        if isinstance(reader, nn.Module) and reader.training:
            raise ValueError("set the frozen reader to evaluation mode")
        with torch.no_grad():
            scores = reader(self.tokens[:,None].expand_as(self.grids).flatten(0,1),
                            self.grids.flatten(0,1), self.time.expand(b,-1).reshape(-1))
        if scores.shape != (b*count,) or not torch.isfinite(scores).all():
            raise ValueError("expected one finite score per intact grid")
        return scores.reshape(b,count)


def candidates(batch, revised=None):
    """Protect every original grid. No calibrated probabilities cross into selection."""
    p = batch.probability
    k = p.shape[1]
    grids = p.argmax(-1).flatten(1,2)
    clock = batch.time.repeat(k)
    if revised is not None:
        if revised.shape != p[:,:,0].shape or not torch.isfinite(revised).all():
            raise ValueError("expected finite [B,K,L,V] revision scores")
        grids = torch.cat((grids, revised.argmax(-1)), 1)
        clock = torch.cat((clock, batch.time[-1].expand(k)))
    return Candidates(batch.tokens, grids, clock)


def _positions(length, layout, device):
    """Generic raster geometry only. No relation tables derived from examples."""
    h, w = (1,length) if layout is None else layout
    if h < 1 or w < 1 or h*w != length:
        raise ValueError("layout must cover every position")
    def axis(n):
        return (torch.arange(n,device=device,dtype=torch.float32)+.5)/n
    xy = torch.stack(torch.meshgrid(axis(h), axis(w), indexing="ij"), -1).reshape(length,2)
    return torch.cat((xy, torch.sin(2*math.pi*xy), torch.cos(2*math.pi*xy)), -1)


def _exchange(evidence, mode, donors):
    """Change only the evidence sent to memory. Keep every anchor untouched."""
    if mode not in ("private", "linked", "marginal", "swap"):
        raise ValueError("unknown information control")
    if mode != "swap":
        if donors is not None:
            raise ValueError("donor maps are only for swap")
        if mode == "marginal":
            return evidence.mean(1,keepdim=True).expand_as(evidence)
        return evidence
    b,k,length = evidence.shape[:3]
    if (donors is None or donors.shape != (b,k,length) or donors.dtype != torch.long
            or donors.device != evidence.device or
            not (donors.sort(1).values == torch.arange(k,device=evidence.device)[None,:,None]).all()):
        raise ValueError("supply one complete attempt permutation at every position")
    return evidence.gather(1, donors[...,None,None].expand_as(evidence))


class Revision(nn.Module):
    """Read spatially bound evidence from an unordered set of attempts.

    Each attempt writes a small number of vectors per category. Every proposed
    edit has its own private state and queries that memory. No edit writes back.
    """
    def __init__(self, width=32, slots=4, rounds=2):
        super().__init__()
        if width < 2 or min(slots, rounds) < 1:
            raise ValueError("width at least two, positive slot count and rounds required")
        self.rounds = rounds
        self.history = nn.Sequential(nn.Linear(4,width), nn.SiLU(), nn.Linear(width,width))
        self.observation = nn.Sequential(nn.Linear(width+8,width), nn.SiLU(), nn.Linear(width,width))
        self.write = nn.Linear(width,slots)
        self.key_value = nn.Linear(width,2*width)
        self.query = nn.Linear(2*width+1,width)
        self.update = nn.Sequential(nn.Linear(4*width+1,width), nn.SiLU(), nn.Linear(width,width))
        self.norm = nn.LayerNorm(width)
        self.delta = nn.Linear(width,1,bias=False)
        # Initialize at the smoothed anchor. Check argmax parity before each deployment.
        nn.init.zeros_(self.delta.weight)

    def encode(self, batch, layout):
        p = batch.probability.float()
        b,k,_,length,vocab = p.shape
        t = batch.time.float()[None,None,:,None,None].expand_as(p)
        last = p[:,:,-1]
        point = torch.stack((p, t, p*t, p-last.unsqueeze(2)), -1)
        record = self.history(point).mean(2)
        original = F.one_hot(batch.tokens.long(),vocab)[:,None].expand_as(last)
        pos = _positions(length,layout,p.device)[None,None,:,None].expand(b,k,-1,vocab,-1)
        return self.observation(torch.cat((record,original.unsqueeze(-1),
                                            last.unsqueeze(-1),pos), -1))

    def memory(self, evidence, mode, donors):
        # Each slot pools positions from just one donor. The attention read
        # subsequently runs over the unordered union of all permitted slots.
        sent = _exchange(evidence,mode,donors)
        weights = self.write(sent).softmax(2)
        slots = torch.einsum("bklvs,bklvd->bvksd",weights,sent)
        return self.key_value(slots).chunk(2,-1)

    def forward(self, batch, *, mode, layout=None, donors=None):
        """Return one normalized log distribution [B,K,L,V] per attempted revision."""
        own = self.encode(batch,layout)
        b,k,length,vocab,width = own.shape
        key,value = self.memory(own,mode,donors)
        slots = key.shape[3]
        key, value = key.flatten(2,3), value.flatten(2,3)
        mask = None
        if mode == "private":
            # Same memory computations and parameters. Block all other attempts.
            index = torch.arange(k,device=own.device)
            mask = index.repeat_interleave(length)[:,None] != index.repeat_interleave(slots)[None,:]
        state = own
        # Finite odds allow a previously unproposed symbol to be generated.
        logits = (.95*batch.probability[:,:,-1].float()+.05/vocab).log()
        for _ in range(self.rounds):
            pooled = state.mean(3,keepdim=True).expand_as(state)
            local = torch.cat((state,pooled,logits.softmax(-1).unsqueeze(-1)), -1)
            query = self.query(local).permute(0,3,1,2,4).flatten(2,3)
            affinity = (query @ key.transpose(-1,-2)) / math.sqrt(width)
            if mask is not None:
                affinity = affinity.masked_fill(mask,-torch.inf)
            read = affinity.softmax(-1) @ value
            read = read.reshape(b,vocab,k,length,width).permute(0,2,3,1,4)
            state = self.norm(state + self.update(torch.cat((local,read,own),-1)))
            logits = logits + self.delta(state).squeeze(-1).float()
        return logits.log_softmax(-1)
