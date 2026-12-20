"""Small CPU-only controls for grouping, lineage, route replication and uncertainty."""
import json
import numpy as np
import pytest
import torch

from .adaptive import METHODS, collect_batch, summarize
from .report import BATCH, EXTEND, REPS, allocate, contrast, costs, evaluate, validate
from .test_adaptive import toy


@pytest.fixture
def record():
    k, x, readers = toy()
    with torch.no_grad():
        batch = collect_batch(k, k, readers, x, 46144)
    a = {name: v.numpy() for name, v in batch.items()}
    y = a.pop("grids")
    mask = y[:, :, 0] % 2 == 0
    outcomes = {"strict": mask, "shortest": mask, "exact": mask & (y[:, :, 1] == 3)}
    a.update(summarize(outcomes, a["choice"], a["route"]))
    return a


def clock():
    return {name: {"seconds": [2. if name == "full" else 1.]*REPS,
                   "extra_bytes": [100]*REPS} for name in METHODS}


def test_complete_synthetic_capture(record):
    validate(record, BATCH)
    result = evaluate([17, 53], [record, record], [clock(), clock()])
    assert result["speedup"] == [2., 2.]
    assert result["batches"] == 1 and not result["efficiency_pass"]
    assert result["metrics"]["strict"]["contrasts"]["reader-replay_reader"]["change_pp"] == 0
    assert result["metrics"]["strict"]["accuracy"]["full"]["pct"] == 100*record["strict"][:, 2].mean()
    assert result["metrics"]["exact"]["accuracy"]["native_short"]["pct"] == 100*record[
        "bank_exact"][np.arange(BATCH), record["e"][:, :8].argmin(1)].mean()
    assert not result["priority_pass"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("defect", ["winner", "swapped", "flags", "tail", "delta", "infinite"])
def test_failed_audit(record, defect):
    if defect == "winner":
        record["choice"][0, 3, 0] = 16
    if defect == "swapped":
        record["route"][:, 1, 0] = np.roll(record["route"][:, 1, 0], 1)
    if defect == "flags":
        record["strict"][0, 0, 0] ^= True
    if defect == "tail":
        row = np.flatnonzero(~record["route"][:, 0, 0])[0]
        record["e"][row, 48] += 100
    if defect == "delta":
        record["compact_choice_delta"][0, 0, 0] ^= True
    if defect == "infinite":
        record["early_score"][0, 0] = np.inf
    with pytest.raises(ValueError):
        validate(record, BATCH)


def test_grouping_preserves_fit_pairing_and_raw_gains():
    a = np.zeros((2, BATCH*2, 4), bool)
    b = a.copy()
    a[0, :BATCH] = True
    b[1, BATCH:, :2] = True
    r = contrast(a, b)
    assert r["gains"] == 64 and r["losses"] == 32
    assert r["reader_pp"] == [0., 0., 25., 25.]
    assert r["solver_pp"] == [50., -25.]
    assert (r["change_pp"], r["low_pp"], r["high_pp"]) == (12.5, -25., 50.)
    assert contrast(a, a)["low_pp"] is None


def test_ties_reset_in_each_batch_and_costs_are_paired():
    selected = allocate(np.ones((2*BATCH, 4)))
    assert np.array_equal(selected[:, 2], np.arange(2*BATCH) % BATCH < EXTEND)
    t = clock()
    for i in range(REPS):
        t["reader"]["seconds"][i] *= i+1
        t["full"]["seconds"][i] *= i+1
    r = costs(t)
    assert r["speedup_vs"]["reader"]["full"] == {"speedup": 2., "low": 2., "high": 2.}
    t["reader"]["seconds"][0] = 0.
    with pytest.raises(ValueError):
        costs(t)
