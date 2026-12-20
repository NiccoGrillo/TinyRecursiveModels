"""Matched failure and continuation forecasts. No maze-specific features or target feedback."""

import math

import numpy as np
import torch

FEATURES = (
    "winning_score", "winning_logit", "winning_energy", "min_energy", "mean_energy",
    "sd_energy", "energy_gap", "score_margin", "logit_margin", "mean_logit", "sd_logit",
    "largest_logit", "mean_score", "sd_score", "distinct", "support", "distance",
    "max_distance", "mean_disagreement", "score_energy_agree",
)
# Ridge acts on standardized features in a summed (not averaged) log likelihood.
PENALTIES = (1., 8., 64., 512., 4096.)
FOLDS = 4
RARE = 20
ROUTES = ("gain", "risk", "reader", "energy")
METHODS = ("short", "full", *ROUTES)
STATS = ("wrong", "rescue_if_wrong", "harm_if_correct")


def early_features(bank, decision, index):
    """One feature row per layout. Only a separate 8-by-42 reader call is admissible."""
    y, e = bank.y, bank.e
    s, v = decision.score.float(), decision.valid_logit.float()
    if (y.ndim != 3 or y.shape[:2] != e.shape or e.ndim != 2 or e.shape[1] != 8
            or e.shape != s.shape or s.shape != v.shape or s.shape != decision.keep.shape
            or index.shape != (len(y),)):
        raise ValueError("use only the isolated eight early candidates")
    rows = torch.arange(len(s), device=s.device)
    def pick(values):
        return values[rows, index]
    # The runner-up is a distinct answer. A repeated single grid gets a zero margin.
    def margin(values):
        a, b = values.masked_fill(~decision.keep, -torch.inf).topk(2).values.unbind(1)
        return torch.where(torch.isfinite(b), a-b, 0.)
    win = pick(y)
    dist = (y != win[:, None]).float().sum(-1)
    pairs = (y[:, :, None] != y[:, None, :]).float().sum(-1)
    ordered = e.sort(1).values
    return torch.stack((
        pick(s), pick(v), pick(e), ordered[:, 0], e.mean(1), e.std(1, unbiased=False),
        ordered[:, 1]-ordered[:, 0], margin(s), margin(v), v.mean(1), v.std(1, unbiased=False),
        v.amax(1), s.mean(1), s.std(1, unbiased=False), decision.keep.float().sum(1),
        (dist == 0).float().sum(1), dist.mean(1), dist.amax(1), pairs.sum((1, 2))/56.,
        (y[rows, e.argmin(1)] == win).all(1).float(),
    ), 1).float()


def conditional_targets(stop, full):
    """Training labels factor E[full-stop] exactly, including regressions."""
    if stop.shape != full.shape or stop.ndim != 1 or stop.dtype != bool or full.dtype != bool:
        raise ValueError("expected two vectors of strict returned-answer outcomes")
    return ((np.ones_like(stop), ~stop), (~stop, full), (stop, ~full))


def scale(x):
    center = x.mean(axis=0)
    std = x.std(axis=0)
    return center, np.where(std > 1e-8, std, 1.)


def design(x, center, std):
    z = ((x-center)/std).clip(-5., 5.)
    return np.column_stack((np.ones(len(x)), z))


def loss_grad_hessian(x, y, beta, penalty):
    """Logistic NLL with one centered observation split equally across the two classes."""
    logit = x @ beta
    p = 1./(1.+np.exp(-logit.clip(-600, 600)))
    reg = np.full(len(beta), penalty, dtype=np.float64)
    reg[0] = 0.
    a = float(beta[0])
    q = 1./(1.+math.exp(-max(-600., min(a, 600.))))
    loss = (np.logaddexp(0., logit) - y*logit).sum() + .5*(reg @ (beta**2))
    loss += np.logaddexp(0., a) - .5*a
    grad = x.T @ (p-y) + reg*beta
    grad[0] += q-.5
    hessian = (x.T * (p*(1.-p))) @ x + np.diag(reg)
    hessian[0, 0] += q*(1.-q)
    return loss, grad, hessian


def coefficients(x, y, penalty):
    beta = np.zeros(x.shape[1])
    beta[0] = math.log((y.sum()+.5) / ((1-y).sum()+.5))
    for _ in range(60):
        loss, grad, hess = loss_grad_hessian(x, y, beta, penalty)
        change = np.linalg.solve(hess, grad)
        if grad @ change < 1.e-10:
            return beta
        alpha = 1.
        while alpha > 1.e-10:
            new = beta-alpha*change
            if loss_grad_hessian(x, y, new, penalty)[0] <= loss - alpha*1.e-4*(grad @ change):
                beta = new
                break
            alpha *= .5
        else:
            raise FloatingPointError("logistic line search failed")
    raise FloatingPointError("logistic fit did not converge")


def component(features, target, folds):
    """Select regularization within the training bank, splitting whole original batches."""
    y = target.astype(np.float64)
    n = len(y)
    pos = int(y.sum())
    counts = dict(n=n, positives=pos)
    if min(pos, n-pos) < RARE:
        # Smoothed base rate even when a training set contains no selected-answer harms.
        c = dict(center=np.zeros(len(FEATURES)).tolist(), std=np.ones(len(FEATURES)).tolist(),
                 beta=[math.log((pos+.5)/(n-pos+.5)), *([0.]*len(FEATURES))])
        return dict(**c, **counts, penalty=None, heldout_nll=None)
    totals = np.zeros(len(PENALTIES))
    for f in range(FOLDS):
        fit, valid = folds != f, folds == f
        if not valid.any():
            continue
        mu, std = scale(features[fit])
        x = design(features[fit], mu, std)
        test = design(features[valid], mu, std)
        for j, penalty in enumerate(PENALTIES):
            beta = coefficients(x, y[fit], penalty)
            logit = test @ beta
            totals[j] += (np.logaddexp(0., logit)-y[valid]*logit).sum()
    penalty = PENALTIES[totals.argmin()]
    mu, std = scale(features)
    beta = coefficients(design(features, mu, std), y, penalty)
    return dict(**counts, penalty=penalty, heldout_nll=(totals/n).tolist(),
                center=mu.tolist(), std=std.tolist(), beta=beta.tolist())


def fit_policy(features, stop, full):
    if (features.shape != (len(stop), len(FEATURES)) or len(stop) != 16384 or
            not np.isfinite(features).all()):
        raise ValueError("malformed training features")
    folds = (np.arange(len(stop))//16) % FOLDS
    return {key: component(features[mask].astype(np.float64), labels[mask], folds[mask])
            for key, (mask, labels) in zip(STATS, conditional_targets(stop, full), strict=True)}


def weights(policy, device):
    packed = []
    for field in ("center", "std", "beta"):
        packed.append(torch.tensor([policy[k][field] for k in STATS], device=device,
                                   dtype=torch.float64))
    return tuple(packed)


def forecasts(features, parameters):
    """Output conditional probabilities and four priorities, largest selected first."""
    if features.ndim != 2 or features.shape[1] != len(FEATURES):
        raise ValueError("wrong feature dimension")
    center, std, beta = parameters
    z = ((features.double()[:, None]-center)/std).clamp(-5., 5.)
    logits = (z*beta[:, 1:]).sum(-1) + beta[:, 0]
    probs = logits.sigmoid()
    risk, rescue, harm = probs.unbind(-1)
    delta = risk*rescue - (1.-risk)*harm
    # risk has precisely the same order as its logit. Keep the probability for calibration.
    return probs, torch.stack((delta, risk, -features[:, 0], features[:, 3]), 1)
