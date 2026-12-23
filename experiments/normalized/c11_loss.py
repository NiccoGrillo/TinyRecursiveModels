"""C11 training-only credit for four challengers alongside four frozen donors.

All hits here mean the supplied reference exactly.  Only the four altered
trajectories A receive gradients.  P are the first four protected answers,
N the native trajectories with A's starts and noise.  L is the cell count.

    e_ji  = -log p_Aj(y_i)                 E_j = sum_i e_ji
    U     = mean_j E_j                     M   = 1 if every P is wrong
    H     = indices j with N_j exact       d_i = fraction of P wrong at i
    r     = stop_gradient(softmax(-E / (16 - 12 * progress)))
    S     = sum_j r_j sum_i (1 + 2 d_i^2) e_ji

When any A is exact, restrict the softmax to those exact whole grids.
Define one cost C per puzzle in total nats:

    M = 0                  C = U
    M = 1 and H nonempty   C = mean_H [E_j + 0.5 sum_i KL(N_ji || A_ji)]
    M = 1 and H empty      C = 32 log(1 + S / 32)

The ordinary objective is mean(U)/L.  Team training minimizes
(mean(U) + sum(w C)/sum(w))/(2 L), w = 1 + 3 M.  The individual term
keeps every trajectory supervised.  Only the second term for cases with
no native success has decreasing marginal cost on large residuals.
"""
from numbers import Real

import torch


def log_probs(logits):
    """EBR log StableMax in double precision, returned as float32.

    Keep the reciprocal's denominator positive even on the unused branch
    at +1.  Using the native float64 normalization also preserves precision
    for near-certain predictions.
    """
    if not logits.is_floating_point() or not logits.ndim or logits.shape[-1] < 2:
        raise ValueError("expected floating logits with a vocabulary axis")
    x = logits.double()
    s = torch.where(x < 0, (1 - x.clamp_max(0)).reciprocal(), 1 + x)
    return (s / s.sum(-1, keepdim=True)).log().float()


def objective(logp, labels, donors, native_logp, team, progress):
    """Compute one loss and detached scalar telemetry without a device sync.

    logp and native_logp are float32 [B,4,L,V] in matched slot order.
    labels are long [B,L] with no ignored tokens, donors integer [B,4,L].
    Progress is a host scalar fraction.  Weight and mass describe puzzle
    weighting before the nonlinear residual's derivative.
    """
    if (logp.ndim != 4 or logp.shape[1] != 4 or min(logp.shape) < 1
            or logp.shape[-1] < 2 or logp.dtype != torch.float32
            or native_logp.shape != logp.shape or native_logp.dtype != torch.float32
            or labels.shape != (logp.size(0), logp.size(2)) or labels.dtype != torch.long
            or donors.shape != logp.shape[:-1]
            or donors.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
            or any(t.device != logp.device for t in (native_logp, labels, donors))):
        raise ValueError("expected matched C11 trajectories, labels and donors")
    if (not isinstance(team, bool) or isinstance(progress, bool)
            or not isinstance(progress, Real) or not 0 <= progress <= 1):
        raise ValueError("expected a team flag and progress in [0,1]")

    length = logp.size(2)
    target = labels[:, None, :].expand_as(donors)
    cell = -logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    nll = cell.sum(-1)
    per_board = nll.mean(-1)
    ordinary = per_board.mean() / length
    errors = donors != target
    miss = errors.any(-1).all(-1)
    temp = 16. - 12. * float(progress)
    weight = 1. + (3. if team else 0.) * miss.float()

    if team:
        native = native_logp.detach()
        with torch.no_grad():
            hit = (native.argmax(-1) == target).all(-1)
            exact = (logp.argmax(-1) == target).all(-1)
            excluded = exact.any(-1, keepdim=True) & ~exact
            credit = (-nll / temp).masked_fill(excluded, -torch.inf).softmax(-1)
            emphasis = 1. + 2. * errors.float().mean(1, keepdim=True).square()

        kl = (native.exp() * (native - logp)).sum((-2, -1))
        keep = ((nll + .5 * kl) * hit).sum(-1) / hit.sum(-1).clamp_min(1)
        residual = ((cell * emphasis).sum(-1) * credit).sum(-1)
        repair = 32. * torch.log1p(residual / 32.)
        cost = torch.where(miss, torch.where(hit.any(-1), keep, repair), per_board)
        loss = .5 * (ordinary + (cost * weight).sum() / weight.sum() / length)
    else:
        loss = ordinary

    mass = .5 * (miss.float().mean() + (weight * miss).sum() / weight.sum())
    return loss, dict(ordinary=ordinary.detach(), effective=loss.detach(),
                      weight=weight.mean(), mass=mass, temperature=loss.new_full((), temp))
