"""C5 single recipient with a temporary term in the frozen EBR energy.

The specialist sees its own observations through step six. Its external writer
supplies coefficients for steps 7–30. Steps 31–42 use the native energy only.
No scoring, labels or donor lookup occurs inside either rollout primitive.
"""
from dataclasses import dataclass

import torch

if __package__:
    from . import rollout as r
else:
    import rollout as r


READS = (2,4,6)
RELEASE = 30
RANK = 8


@dataclass(frozen=True)
class Prefix:
    args: tuple    # x, z4, z6 [B,L,D], then probabilities [B,L,3,V]
    draw: int


@dataclass
class Outcome:
    grid: torch.Tensor           # byte [B,L], native argmax before rounding
    logp: torch.Tensor           # [B,L,V] at step 42
    intermediate: torch.Tensor   # [B,L,V] at step 30
    z: torch.Tensor              # detached [B,L,D] at step 42
    first: torch.Tensor          # detached [B,L,D] at step 7


def _head(base):
    head = base.level.energy.energy_head
    if getattr(head,"coeff",None) is not None:
        raise ValueError("unexpected preexisting energy coefficients")
    projection = getattr(head,"projection",None)
    if isinstance(projection,torch.nn.Module):
        allowed = set(projection.parameters())
    elif isinstance(projection,torch.nn.Parameter):
        allowed = {projection}
    else:
        allowed = set()
    if any(p.requires_grad and p not in allowed for p in base.parameters()):
        raise ValueError("freeze the native EBR parameters")
    return head, any(p.requires_grad for p in allowed)


@torch.no_grad()
def prefix(base, tokens, draw):
    """One native worker. Save the original six-step state for paired suffixes."""
    _head(base)
    if tokens.ndim != 2 or not len(tokens):
        raise ValueError("expected a nonempty token batch")
    fresh,step,log_stablemax = r._ops()
    r._seed(tokens.device,draw)
    x = base.input_embeddings(tokens)
    z = fresh(base,x)
    r._seed(x.device,draw+7)
    history = []
    for t in range(1,READS[-1]+1):
        z = r._advance(base,step,z,x,False)
        if t in READS:
            history.append(log_stablemax(base.decode(z).double(),-1).float().exp())
        if t == READS[1]:
            lag = z
    return Prefix((x,lag,z,torch.stack(history,-2)),draw)


def suffix(base, prefix, coeff, noise=None):
    """Use one matched continuation stream with or without the residual.

    With gradients enabled, the projection or coefficients may require a
    derivative. Replay through the clean tail as well as the active steps.
    Explicit noise seeds replace draw+8, including when the seed is zero.
    """
    head,train_projection = _head(base)
    x,z = prefix.args[0],prefix.args[2]
    if coeff is not None:
        if not hasattr(head,"coeff"):
            raise ValueError("an active suffix requires a wrapped energy head")
        if (coeff.shape != (*x.shape[:2],RANK) or coeff.device != x.device
                or not coeff.is_floating_point()):
            raise ValueError("expected floating coefficients [B,L,8] on the solver device")
    graded = (coeff is not None and torch.is_grad_enabled()
              and (coeff.requires_grad or train_projection))
    if graded:
        if not base.level.training:
            raise ValueError("put the frozen EBR level in training mode for derivative replay")
        if any(hasattr(m,"_ensure_verified") and not m._verified for m in base.level.modules()):
            raise ValueError("prime EBR attention before a graded suffix")
    _,step,log_stablemax = r._ops()
    r._seed(x.device,prefix.draw+8 if noise is None else noise)
    with torch.set_grad_enabled(graded):
        try:
            if coeff is not None:
                # Never register an external Parameter as part of the solver.
                head.coeff = coeff.view_as(coeff) if isinstance(coeff,torch.nn.Parameter) else coeff
            for t in range(READS[-1]+1,RELEASE+1):
                z = r._advance(base,step,z,x,graded)
                if t == READS[-1]+1:
                    first = z.detach()
        finally:
            if coeff is not None:
                head.coeff = None
        intermediate = log_stablemax(base.decode(z).double(),-1).float()
        for _ in range(RELEASE,r.DEPTH):
            z = r._advance(base,step,z,x,graded)
        raw = base.decode(z)
        logp = log_stablemax(raw.double(),-1).float()
    return Outcome(raw.detach().argmax(-1).byte(),logp,intermediate,z.detach(),first)
