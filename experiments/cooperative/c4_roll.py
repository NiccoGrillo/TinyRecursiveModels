"""C4 recipient rollouts. Hold the solver, step-six state and noise fixed.

The only differentiable input is one temporary field per worker. No worker
reads any other worker after the prefix. Replay a different field under the
same seed to obtain the potential endings for joint panel reconstruction.
"""
from dataclasses import dataclass

import torch

if __package__:
    from . import rollout as r
else:
    import rollout as r


@dataclass(frozen=True)
class Prefix:
    args: tuple     # x, lag, z, own, donors, edges, roles in C3 controller order
    draw: int


@dataclass
class Outcome:
    grid: torch.Tensor           # byte [B,4,L]
    logp: torch.Tensor           # [B,4,L,V] at step 42
    intermediate: torch.Tensor   # [B,4,L,V] at step 18
    support: torch.Tensor        # [B,4] changed positions after rounding
    rms: torch.Tensor            # [B,4] RMS over all positions and channels
    z: torch.Tensor              # detached [4*B,L,D] in solver order


def _frozen(base):
    if any(p.requires_grad for p in base.parameters()):
        raise ValueError("C4 requires a frozen recipient, including its energy level")


@torch.no_grad()
def prefix(base, tokens, donors, draw):
    """Run the same six native steps and observations as C3, exactly once."""
    _frozen(base)
    if tokens.ndim != 2 or not len(tokens):
        raise ValueError("expected a nonempty recipient batch")
    fresh, step, log_stablemax = r._ops()
    b = len(tokens)
    r._seed(tokens.device, draw)
    x = base.input_embeddings(tokens)
    packed_x = x.repeat(r.K,1,1)
    z = fresh(base,packed_x)
    edges = r.cycle(torch.rand(b,r.K,device=x.device).argsort(1))
    roles = torch.randn(b,r.K,r.ROLES,device=x.device)
    r._seed(x.device,draw+7)
    history = []
    reads = r.OBSERVE[0]
    for t in range(1,reads[-1]+1):
        z = r._advance(base,step,z,packed_x,False)
        if t in reads:
            history.append(r.unpack(log_stablemax(base.decode(z).double(),-1).float()).exp())
        if t == reads[1]:
            lag = r.unpack(z)
    own = torch.stack(history,-2)
    if donors.shape != own.shape or donors.device != x.device:
        raise ValueError("expected aligned donor histories [B,4,L,3,V]")
    return Prefix((x,lag,r.unpack(z),own,donors.detach(),edges,roles),draw)


def suffix(base, prefix, field, noise=None):
    """Apply a field on steps 7–18 and restore the original input on 19–42.

    An explicit noise seed replaces draw+8. Rewind and generate one tensor at
    each C3 microstep, so six actions need no persistent 36-tensor noise tape.
    For writer gradients prime the frozen level and leave it in training mode.
    """
    _frozen(base)
    x,initial = prefix.args[0],prefix.args[2]
    if field.shape != initial.shape or field.dtype != torch.float32 or field.device != x.device:
        raise ValueError("expected a float32 field [B,4,L,D] on the recipient device")
    graded = torch.is_grad_enabled() and field.requires_grad
    if graded:
        if not base.level.training:
            raise ValueError("writer gradients require the frozen EBR level in training mode")
        if any(hasattr(m,"_ensure_verified") and not m._verified for m in base.level.modules()):
            raise ValueError("prime EBR attention before the first graded suffix")
    _,step,log_stablemax = r._ops()
    original = x.repeat(r.K,1,1)
    z = r.packed(initial)
    with torch.set_grad_enabled(graded):
        temporary = (original.float()+r.packed(field)).to(original.dtype)
        r._seed(x.device,prefix.draw+8 if noise is None else noise)
        for t in range(r.OBSERVE[0][-1]+1,r.DEPTH+1):
            context = temporary if t <= r.RELEASE[0] else original
            z = r._advance(base,step,z,context,graded)
            if t == r.RELEASE[0]:
                intermediate = r.unpack(log_stablemax(base.decode(z).double(),-1).float())
        raw = base.decode(z)
        logp = r.unpack(log_stablemax(raw.double(),-1).float())
    grid = r.unpack(raw.detach().argmax(-1).byte())
    moved = temporary.detach().float()-original.float()
    support = r.unpack(moved.ne(0).any(-1).sum(-1))
    rms = r.unpack(moved.square().mean((-1,-2)).sqrt())
    return Outcome(grid,logp,intermediate,support,rms,z.detach())
