"""Small arithmetic and forward-only CPU fixtures, without solver training or data."""
import numpy as np
import pytest
import torch

from ..live_budget.adaptive import Bank, BATCH, EXTEND, allocate, prefix, read
from ..live_budget.test_adaptive import toy
from .priority import (FEATURES, STATS, METHODS, ROUTES, conditional_targets,
                       early_features, forecasts, loss_grad_hessian, weights)
from .rollout import collect, deploy


def params(i=0):
    """Fixed coefficients designed to distinguish rescue from failure probability."""
    n = len(FEATURES)
    vals = {k: dict(center=[0.]*n, std=[1.]*n, beta=[0.]*(n+1)) for k in STATS}
    vals["wrong"]["beta"][1] = -1.
    vals["rescue_if_wrong"]["beta"][2] = 2.+.05*i
    vals["harm_if_correct"]["beta"][0] = -7.
    return weights(vals, "cpu")


def test_forecast_delta_risk_and_ties():
    x = torch.zeros(16, len(FEATURES))
    x[:8, 0] = -2.
    x[:8, 1] = -3.
    x[8:, 1] = 3.
    p, score = forecasts(x, params())
    assert torch.allclose(score[:, 0], p[:, 0]*p[:, 1]-(1-p[:, 0])*p[:, 2])
    assert torch.equal(score[:, 1], p[:, 0])
    assert allocate(-score[:, 0]).tolist() == [8, 9, 10, 11, 12]
    assert allocate(-score[:, 1]).tolist() == [0, 1, 2, 3, 4]
    assert allocate(-score[:, 3]).tolist() == [0, 1, 2, 3, 4]
    targets = conditional_targets(np.array([False, True, True, False]),
                                  np.array([True, False, True, False]))
    assert [v[m].tolist() for m, v in targets] == [
        [True, False, False, True], [True, False], [True, False]]


def test_newton_objective_gradient_and_curvature():
    rng = np.random.default_rng(413)
    x = np.column_stack((np.ones(13), rng.normal(size=(13, 4))))
    y = rng.integers(0, 2, 13).astype(float)
    beta, v = rng.normal(size=(2, 5))
    _, g, h = loss_grad_hessian(x, y, beta, 8.)
    eps = 1.e-5
    up, high, _ = loss_grad_hessian(x, y, beta+eps*v, 8.)
    down, low, _ = loss_grad_hessian(x, y, beta-eps*v, 8.)
    assert np.isclose((up-down)/(2*eps), g @ v, atol=1e-8)
    np.testing.assert_allclose((high-low)/(2*eps), h @ v, atol=1e-8)
    assert np.linalg.eigvalsh(h).min() > 0


@torch.no_grad()
def test_no_future_features_and_duplicate_scores():
    ops, x, readers = toy()
    _, bank = prefix(ops, ops, x, 90189)
    y = bank.y[:, :1].expand_as(bank.y).contiguous()
    same = Bank(bank.e, y)
    d = read(readers[0], x, same, 8, 42)
    f = early_features(same, d, d.choose())
    assert torch.isfinite(f).all() and f.shape == (BATCH, len(FEATURES))
    assert (f[:, 7:9] == 0).all() and (f[:, 14] == 1).all() and (f[:, 15] == 8).all()
    with pytest.raises(ValueError, match="isolated"):
        early_features(same.append(bank), d, d.choose())


@torch.no_grad()
def test_standalone_compact_endings_and_order():
    ops, x, readers = toy()
    pars = [params(i) for i in range(len(readers))]
    out = collect(ops, ops, readers, x, 87719, pars)
    assert out["route"].shape == (BATCH, len(ROUTES), 4)
    assert out["grids"].shape == (BATCH, len(METHODS), 4, x.shape[-1])
    assert (out["route"].sum(0) == EXTEND).all()
    for i, method in enumerate(METHODS):
        for j in (0, 3):
            assert torch.equal(out["grids"][:, i, j],
                               deploy(ops, ops, readers[j], x, 87719, pars[j], method))
    assert not out["compact_drift"].any()
    assert torch.equal(out["grids"][:, 2:], torch.where(
        out["route"][..., None], out["grids"][:, 1:2], out["grids"][:, :1]))
    assert torch.equal(out["route"][:, -1], out["route"][:, -1, :1].expand(-1, 4))
    assert (out["distinct_calls"] <= 13).all()
