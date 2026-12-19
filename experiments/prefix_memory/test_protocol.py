"""Analytic fixtures only. No official files, model fitting or inference here."""
import math
from types import SimpleNamespace

import pytest
import torch

from .protocol import (ARMS, CHUNK, GAP, GRADED, PACK, SEEDS, STEPS, TRAIN,
                       objective, plan, portfolio, rate)


@pytest.mark.parametrize("seed", SEEDS)
def test_episodes(seed):
    schedules = [plan(seed) for _ in ARMS]
    ids = []
    width_count = set()
    for trial in zip(*schedules, strict=True):
        s,k,t,rows = trial[0]
        for other in trial[1:]:
            assert other[:3] == (s,k,t) and torch.equal(other[3],rows)
        assert k*len(rows) == PACK
        width_count.add(k)
        assert 1 <= t <= 4
        if t == 1:
            ids.extend(rows.tolist())
        else:
            assert k == last[0] and t == last[1]+1 and torch.equal(rows,last[2])
        last = k,t,rows
    assert s == STEPS
    assert len(set(ids)) == len(ids) == {17:32298, 53:31932}[seed]
    assert 0 <= min(ids) <= max(ids) < TRAIN
    assert width_count == {1,2,4,8}


def test_clock():
    assert 0 < rate(1) < rate(400) == 1 and math.isclose(rate(STEPS), .15)
    assert list(range(CHUNK-GRADED, CHUNK, GAP)) == [30,36]
    assert CHUNK % GAP == 0


def test_portfolio_is_whole_board():
    # The incorrect per-token oracle gets zero. Both real trajectories pay 4.
    cost = torch.tensor([[[8.,0.]], [[0.,8.]]], requires_grad=True)
    obj = portfolio(cost)
    assert obj.item() == 4.
    obj.backward()
    assert torch.allclose(cost.grad, torch.full_like(cost, .25))
    assert torch.isclose(portfolio(cost.repeat(4,1,1)), obj)
    assert 0 < portfolio(torch.cat((cost, cost[:1]*0))) < obj


def test_forecast_does_not_move_its_distillation_target():
    y = torch.zeros(1,2,dtype=torch.long)
    p = torch.tensor([[[[.25,.75],[.5,.5]]]]).log().requires_grad_()
    f = torch.zeros_like(p,requires_grad=True)
    target = p.detach().clone().requires_grad_()
    out = SimpleNamespace(logp=p, ramp=[p]*4, convergence=torch.zeros(1),
                          targets=[(f,target)])
    loss, stats = objective(out, y, "exchange")
    loss.backward()
    assert torch.isfinite(stats).all() and f.grad.abs().sum() > 0
    assert target.grad is None and p.grad.abs().sum() > 0
