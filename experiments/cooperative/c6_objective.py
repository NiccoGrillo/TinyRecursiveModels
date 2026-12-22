"""C6 training only. Use six uncovered layouts and two retention controls.

The same-noise frozen release is evaluated anew at every visit. Neither
correctness nor a future state is available when the writer acts at step six.
"""
import math

import torch
from torch.nn import functional as F


STEPS, BATCH, MISSES = 3600, 8, 6
ARMS = ("full", "private", "ungated")
SAMPLING_SEED, DRAW_START = 520151, 520000000


def rate(t):
    if not 1 <= t <= STEPS:
        raise ValueError("outside the frozen schedule")
    phase = math.pi * max(t - 200, 0) / (STEPS - 200)
    return .00035 * min(1., t / 200) * (.55 + .45 * math.cos(phase))


def _cycles(pool, width, generator):
    """Uniform shuffled epochs with no repeated bank row within a batch."""
    if len(pool) < width:
        raise ValueError("insufficient distinct layouts in a C6 stratum")
    tail = pool[:0]
    while True:
        order = pool[torch.randperm(len(pool), generator=generator)]
        if len(tail):
            # A partial batch spans the epoch boundary. Move repeats out
            # of its prefix without dropping or duplicating any example.
            repeated = torch.isin(order, tail)
            order = torch.cat((tail, order[~repeated], order[repeated]))
        stop = len(order) // width * width
        yield from order[:stop].split(width)
        tail = order[stop:]


def plan(bank):
    """Yield CPU row offsets, not global maze identifiers, and matched noise."""
    v = bank["valid"].cpu()
    if v.ndim != 2 or v.shape[1] != 7 or v.dtype != torch.bool:
        raise ValueError("seven frozen validity flags required")
    if "ids" in bank:
        ids = bank["ids"].cpu()
        if ids.shape != (len(v),) or ids.unique().numel() != len(v):
            raise ValueError("repeated or misaligned training identifiers")
    gen = torch.Generator().manual_seed(SAMPLING_SEED)
    covered = v.any(1)
    hard = _cycles(torch.where(~covered)[0], MISSES, gen)
    controls = _cycles(torch.where(covered)[0], BATCH - MISSES, gen)
    for t in range(1, STEPS + 1):
        rows = torch.cat((next(hard), next(controls)))
        yield t, rows[torch.randperm(BATCH, generator=gen)], DRAW_START + 20 * t


def sample(bank, ids):
    """Select the frozen seven-worker history shared by all matched arms."""
    ix = ids.to(bank["x"].device)
    out = {k: bank[k][ix] for k in ("x", "y", "grid", "valid", "p")}
    out["miss"] = ~out["valid"].any(1)
    return out


def _mean(values, mask):
    # Empty strata contribute exactly zero, retaining a finite derivative.
    return (values * mask).sum() / mask.sum().clamp_min(1)


def _row_terms(logp, reference, goal):
    p = logp.float()
    q = reference.detach().float()
    nll = -p.gather(-1, goal[..., None]).squeeze(-1).sum(-1)
    kl = (q.exp() * (q - p)).sum((-2, -1))
    return nll, kl


def objective(out, ref, decision, batch, arm, ok, previous):
    """Counterfactual credit on the same prefix and continuation noise.

    Correct a failure of both the seven and the original release. Preserve
    the release's distribution when it succeeded alone. Apply only a small
    retention term on covered cases, with no imitation of teammates. Use a
    verified alternative from the worker itself if it already succeeded.
    Scaling the sequence sums by sqrt(L) sets their scale relative to the
    scalar gate loss. No layout is multiplied by a difficulty weight.
    """
    if arm not in ARMS or (arm == "ungated") != (decision.logit is None):
        raise ValueError("inconsistent C6 arm and gate")
    miss = batch["miss"]
    if any(v.shape != (len(out.grid),) or v.dtype != torch.bool for v in (miss, ok, previous)):
        raise ValueError("expected one boolean flag per layout")
    need = miss & ~previous
    keep = miss & previous
    goal = torch.where(ok[:, None], out.grid, batch["y"]).long()
    end, kl = _row_terms(out.logp, ref.logp, goal)
    mid, kl_mid = _row_terms(out.intermediate, ref.intermediate, goal)
    scale = math.sqrt(goal.shape[1])
    repair = _mean((end + .1 * mid) / scale, need)
    identity = (kl + .1 * kl_mid) / scale
    preserve = _mean(identity, keep)
    retention = _mean(identity, ~miss)

    bce = end.new_zeros(())
    if decision.logit is not None:
        logit = decision.logit.float()
        # A newly gained solution earns an extra opening incentive. Keeping
        # the weaker term on unsolved cases allows a closed gate to reopen
        # even before the specialist achieves its first unique success.
        close_loss = F.softplus(logit)
        open_loss = F.softplus(-logit)
        bce = (.50 * _mean(close_loss, keep) + .25 * _mean(open_loss, need)
               + .25 * _mean(open_loss, need & ok))
    loss = .55 * repair + .40 * preserve + .05 * retention + .25 * bce
    stats = dict(nll=end.detach().mean(), repair=repair.detach(), preserve=preserve.detach(),
                 retention=retention.detach(), bce=bce.detach(), gate=decision.gate.detach().mean(),
                 raw_rms=decision.raw.detach().float().square().mean().sqrt())
    return loss, stats
