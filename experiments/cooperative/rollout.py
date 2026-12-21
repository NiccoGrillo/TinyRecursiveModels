"""C3 recipient rollouts with fixed donors and two temporary input fields.

Use roll() with gradients for training and deploy() for a native inference
pass. The trainer configures and primes the recipient's second-order EBR
backend before calling this module. No answer key or case flag is accepted.
"""
from dataclasses import dataclass

import torch

if __package__:
    from ..conditional_paths.proposal import replay_value
    from ..paired_generation.pg_model import cycle
    from .controller import ARMS, K, ROLES
else:
    from proposal import replay_value
    from pg_model import cycle
    from controller import ARMS, K, ROLES


DEPTH = 42
OBSERVE = ((2,4,6),(20,22,24))
RELEASE = (18,30)


@dataclass
class Rollout:
    grid: torch.Tensor                 # [B,4,L], argmax before probability rounding
    logp: torch.Tensor                 # [B,4,L,V] stablemax
    fields: tuple                      # two float32 [B,4,L,D] updates
    intermediate: tuple                # logp at 18 and 30
    z: torch.Tensor                    # detached [4*B,L,D], for common energy ranking
    x: torch.Tensor                    # detached original input in the same lane order


def unpack(t):
    return t.unflatten(0,(K,-1)).transpose(0,1).contiguous()


def packed(t):
    return t.transpose(0,1).flatten(0,1).contiguous()


def _seed(device, draw):
    if device.type == "cuda":
        torch.cuda.manual_seed(draw)
    else:
        torch.random.default_generator.manual_seed(draw)


def _ops():
    # Upstream modules are supplied by the flat GPU stage. The TRM repository
    # also defines models.losses, which is not the EBR stablemax implementation.
    from backbone import fresh, step
    from models.losses import log_stablemax
    return fresh, step, log_stablemax


def _advance(base, step, z, x, graded):
    # Draw once, at the same shape and precision as backbone.step. This is
    # especially important for comparing different evidence arms.
    eps = .4*torch.randn_like(z)
    if not graded:
        return step(base,z,x,eps)
    # The fused second-order kernel can round differently. Propagate its
    # local derivative evaluated at the actual inference state and noise,
    # always retaining the native ungraded forward value for the next step.
    with torch.no_grad():
        actual = step(base,z.detach(),x.detach(),eps)
    local = step(base,z,x,eps)
    if not local.requires_grad:
        raise RuntimeError("detached descent in the recipient energy network")
    return replay_value(actual,local)


def roll(base, controller, tokens, donors, draw, arm):
    """Four fresh starts. The only trainable modules are level and controller.

    We keep both live observations in one graph, including the effect of the
    first intervention on the second. 'off' is the same recipient with all
    writes disabled. The caller supplies raw histories in pg_cache order.
    """
    if arm not in (*ARMS,"off") or tokens.ndim != 2 or not len(tokens):
        raise ValueError("unrecognized arm or empty recipient batch")
    graded = torch.is_grad_enabled()
    if graded:
        if not base.level.training or not any(p.requires_grad for p in base.level.parameters()):
            raise ValueError("graded rollout requires the trainable EBR level in training mode")
        if any(p.requires_grad for n,p in base.named_parameters() if not n.startswith("level.")):
            raise ValueError("freeze the recipient embedding and readout")
        # Upstream verification reseeds the global generator. Run it once in
        # branches.prime(base) before drawing the first recipient noise.
        if any(hasattr(m,"_ensure_verified") and not m._verified for m in base.level.modules()):
            raise ValueError("prime EBR attention before the first graded rollout")
    fresh, step, log_stablemax = _ops()
    b = len(tokens)
    with torch.no_grad():
        _seed(tokens.device,draw)
        x = base.input_embeddings(tokens).repeat(K,1,1)
        z = fresh(base,x)
        edges = cycle(torch.rand(b,K,device=x.device).argsort(1))
        roles = torch.randn(b,K,ROLES,device=x.device)
        if arm != "off":
            donors = donors.detach()

    def probabilities(state):
        return unpack(log_stablemax(base.decode(state).double(),-1).float())

    def write(round_id, state, lag, history):
        if arm == "off":
            return x.new_zeros((b,K,*x.shape[1:]),dtype=torch.float32)
        # Keep the second read from perturbing the ongoing noise stream.
        devices = [x.device] if x.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            field = controller(x[:b],lag,unpack(state),torch.stack(history,-2),
                               donors,edges,roles,arm,round_id)
        if field.dtype != torch.float32 or field.shape != (b,K,*x.shape[1:]):
            raise ValueError("expected a float32 input field [B,4,L,D]")
        return field

    # Same seeds as recovery.observe and recovery.finish. The second seed
    # runs uninterrupted through steps 7..42, including the second write.
    _seed(x.device,draw+7)
    t = 0
    fields, intermediate = [], []
    for round_id, (reads, end) in enumerate(zip(OBSERVE, RELEASE, strict=True)):
        history = []
        lag = None
        while t < reads[-1]:
            z = _advance(base,step,z,x,graded)
            t += 1
            if t in reads:
                history.append(probabilities(z).exp())
            if t == reads[1]:
                lag = unpack(z)
        field = write(round_id,z,lag,history)
        fields.append(field)
        temporary = x if arm=="off" else (x.float()+packed(field)).to(x.dtype)
        if round_id==0:
            _seed(x.device,draw+8)
        while t < end:
            z = _advance(base,step,z,temporary,graded)
            t += 1
        intermediate.append(probabilities(z))
    while t < DEPTH:
        z = _advance(base,step,z,x,graded)
        t += 1
    raw = base.decode(z)
    grid = unpack(raw.detach().argmax(-1).byte())
    logp = unpack(log_stablemax(raw.double(),-1).float())
    return Rollout(grid,logp,tuple(fields),tuple(intermediate),z.detach(),x.detach())


@torch.no_grad()
def deploy(base, controller, tokens, donors, draw, arm):
    """One native solve. No derivative replay, targets or action alternatives."""
    return roll(base,controller,tokens,donors,draw,arm)
