"""Frozen shared data schedule, objective and constants. No pretrained solver imports."""
import math
import random

import torch
import torch.nn.functional as F

STEPS, PACK, TRAIN = 12000, 24, 32768
CHUNK, GAP, GRADED = 42, 6, 12
EMA, WARM = .995, 400
PEAK = (1e-5, 6e-4)
ARMS, SEEDS = ("exchange", "private", "plain"), (17, 53)
WIDTHS = (1, 2, 4, 4, 8, 8, 8, 8)
LENGTHS = (1, 2, 3, 4, 4)
TEMPERATURE = 4.


def rate(step):
    fraction = max(0, step-WARM)/(STEPS-WARM)
    return min(step/WARM, 1.) * (.15 + .85 * .5 * (1 + math.cos(math.pi * fraction)))


def plan(seed, steps=STEPS):
    """Shuffle whole layouts. Only renewals consume new IDs. No candidate can see IDs."""
    rng = random.Random(seed+119)
    g = torch.Generator().manual_seed(seed+223)
    pool = torch.empty(0, dtype=torch.int64)
    left = 0
    for s in range(1, steps+1):
        if not left:
            k = rng.choice(WIDTHS)
            left = rng.choice(LENGTHS)
            n = PACK//k
            if len(pool) < n:
                pool = torch.cat((pool, torch.randperm(TRAIN, generator=g)))
            ids, pool = pool[:n], pool[n:]
            index = 0
        left -= 1
        index += 1
        yield s, k, index, ids


def portfolio(nll):
    """A soft minimum of *complete* trajectories, averaged over real examples.

    nll is (width, batch, tokens). The normalizer makes duplication invariant.
    """
    cost = nll.sum(-1)
    return (math.log(len(cost))-torch.logsumexp(-cost/TEMPERATURE, dim=0)).mean()*TEMPERATURE/nll.size(-1)


def objective(result, target, arm):
    # Training labels are supplied after the full rollout. None enter temporal memory.
    def loss_tokens(logp):
        return -logp.gather(-1, target[None, ..., None].expand(*logp.shape[:-1], 1)).squeeze(-1)
    nll = loss_tokens(result.logp)
    correct = result.logp.detach().argmax(-1).eq(target).all(-1).float()
    endpoint, best = nll.mean(), portfolio(nll)
    competence = endpoint if arm == "plain" else .75*endpoint + .25*best
    ramp = sum((i+1)*loss_tokens(p).mean() for i, p in enumerate(result.ramp))/10
    conv = F.binary_cross_entropy_with_logits(result.convergence, correct.flatten())
    predict = endpoint.new_zeros(())
    for forecast, observed in result.targets:
        # Distill the solver's actual distribution six steps later. No true labels.
        predict = predict + F.kl_div(forecast.log_softmax(-1), observed.detach(),
                                     reduction="none", log_target=True).sum(-1).mean()/len(result.targets)
    loss = competence + .5*ramp + .02*conv + .08*predict
    metrics = torch.stack([loss, endpoint, best, ramp, conv, predict, correct.mean(),
                           correct.amax(0).mean()]).detach()
    return loss, metrics
