"""Audit synthetic deployed records and counterfactual accounting without model fitting."""
import json

import numpy as np
import pytest
import torch

from ..live_budget.test_adaptive import toy
from .priority import METHODS, STATS
from .report import (BATCH, EXTEND, REPS, calibration, contrast, losses, metric,
                     passes, timing, validate)
from .rollout import collect
from .test_priority import params


def test_two_fits_share_one_allocation(tmp_path):
    from .report import jobs
    (tmp_path/"jobs.txt").write_text("731 value1 480 value both\n")
    (tmp_path/"allocation.psv").write_text(
        "JobIDRaw|TimelimitRaw|ElapsedRaw|State|ExitCode|AllocTRES\n"
        "731|480|7200|COMPLETED|0:0|cpu=72,gres/gpu=1\n")
    selected, seconds, failures = jobs(tmp_path)
    assert selected == {17: ("731", 7200), 53: ("731", 7200)}
    assert seconds == 7200 and not failures


@pytest.fixture
def record():
    ops, x, readers = toy()
    pars = [params(i) for i in range(len(readers))]
    with torch.no_grad():
        batch = collect(ops, ops, readers, x, 178199, pars)
    a = {k: v.numpy() for k, v in batch.items()}
    y = a.pop("grids")
    strict = y[..., 0] % 2 == 0
    a.update(strict=strict, shortest=strict.copy(), exact=strict & (y[..., 1] == 3))
    configs = []
    for mu, std, beta in pars:
        configs.append({k: dict(center=mu[j].tolist(), std=std[j].tolist(), beta=beta[j].tolist(),
                                n=400, positives=200) for j, k in enumerate(STATS)})
    return a, configs


def test_forecast_reconstruction_and_deployment(record):
    a, configs = record
    validate(a, configs, BATCH)
    summary = metric([a, a], "strict")
    cal = calibration(a, configs)
    assert cal["by_priority"]["gain"]["shared_slots"] == EXTEND*4
    assert cal["wrong"]["n"] == BATCH*4
    assert summary["contrasts"]["gain-replay_gain"]["change_pp"] == 0
    assert summary["accuracy"]["gain"]["pct"] <= summary["replay_oracle_pct"]
    assert summary["accuracy"]["gain"]["pct"] == 100*a["strict"][:, 2].mean()
    assert summary["replay_uniform_expected_pct"] == pytest.approx(
        100*((1-EXTEND/BATCH)*a["strict"][:, 0].mean()+EXTEND/BATCH*a["strict"][:, 1].mean()))
    json.dumps([summary, cal], allow_nan=False)


@pytest.mark.parametrize("defect", ["forecast", "priority", "mask", "halt", "drift", "invalid", "calls"])
def test_failed_audit(record, defect):
    a, configs = record
    row = np.flatnonzero(~a["route"][:, 0, 0])[0]
    if defect == "forecast":
        a["probs"][row, 0, 2] += .2
    if defect == "priority":
        a["priority"][row, 0, 0] += .2
    if defect == "mask":
        a["route"][row, 0, 0] = True
    if defect == "halt":
        a["choice"][row, 2, 0] = 9
    if defect == "drift":
        a["compact_drift"][row, 0, 0] = True
    if defect == "invalid":
        a["strict"][row, 0, 0] = False
        a["exact"][row, 0, 0] = True
    if defect == "calls":
        a["distinct_calls"][row] = 0
    with pytest.raises(ValueError):
        validate(a, configs, BATCH)


def test_paired_units_and_zero_event_rule():
    a = np.zeros((2, 4*BATCH, 4), dtype=bool)
    zero = contrast(a, a)
    assert zero["low_pp"] is None and not passes(zero)
    b = a.copy()
    b[:, :BATCH, :] = True
    diff = contrast(b, a)
    assert diff["change_pp"] == 25 and diff["gains"] == 2*BATCH*4
    # Resampling individual decisions instead would exclude zero.
    assert diff["low_pp"] == 0 and not passes(diff)
    assert losses(np.empty(0), np.empty(0, bool)) is None
    clock = {k: dict(seconds=[2. if k == "full" else 1.]*REPS,
                     extra_bytes=[123]*REPS) for k in METHODS}
    assert timing(clock)["gain"]["layouts_per_second"] == BATCH
    clock["risk"]["seconds"].pop()
    with pytest.raises(ValueError):
        timing(clock)


def test_oracle_charges_forced_harms():
    a = np.ones((BATCH, len(METHODS), 4), bool)
    a[:, 1] = False
    route = np.zeros_like(a[:, 2:])
    route[:EXTEND] = True
    a[:, 2:] = ~route
    result = metric([dict(strict=a, route=route)], "strict")
    assert result["replay_oracle_pct"] == 100*(1-EXTEND/BATCH)
