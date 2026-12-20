"""Small synthetic shape and answer parity checks, without a solver or benchmark."""
import hashlib
import json
from pathlib import Path

import pytest
import torch

from ..live_budget.test_adaptive import toy
from ..live_budget.adaptive import BATCH, EXTEND, prefix
from ..marginal_value import rollout
from ..marginal_value.priority import weights
from .paths import (CAPACITY, METHODS, POLICY, ROUTES, collect, columns, deploy,
                    selected, wide)


def frozen():
    path = (Path(__file__).resolve().parents[1] /
            "marginal_value/evidence/jobs/9707276/17/9707276/policy.json")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == POLICY
    return [weights(p, "cpu") for p in json.loads(path.read_text())["policies"]]


@torch.no_grad()
def test_simultaneous_width_prefix_parity():
    k, x, _ = toy()
    _, short = prefix(k, k, x, 415)
    bank = wide(k, k, x, 415, "wide16")
    k.shapes.clear()
    more = wide(k, k, x, 415, "wide18")
    assert k.shapes == [18*BATCH]*30+[9*BATCH]*24
    for field in ("e", "y"):
        assert torch.equal(getattr(short, field), getattr(bank, field)[:, :8])
        assert torch.equal(getattr(bank, field), getattr(more, field)[:, :16])
    assert not torch.equal(more.y[:, :2], more.y[:, 16:])


@torch.no_grad()
def test_mask_and_standalone_parity():
    k, x, readers = toy()
    params = frozen()
    data = collect(k, k, readers, x, 7122, params)
    assert data["grids"].shape == (BATCH, CAPACITY, x.shape[-1])
    assert data["scores"].shape == (BATCH, 4, sum(len(columns(m, 0)) for m in METHODS))
    assert data["route"].sum(0).eq(EXTEND).all()
    assert data["route"].shape == (BATCH, len(ROUTES), 4)
    assert not data["compact_drift"].any()
    assert k.shapes.count(EXTEND*8) == 90*data["distinct_calls"][0].item()
    assert k.shapes.count(EXTEND*4) == 72*data["distinct_calls"][0].item()
    seen = set()
    for j in range(4):
        for name in METHODS:
            seen.update(columns(name, j))
            answer = selected(data, name, j)
            fn = lambda func, key: func(k, k, readers[j], x, 7122, params[j], key)
            assert torch.equal(answer, fn(deploy, name))
            if name != "wide18":
                assert torch.equal(answer, fn(rollout.deploy, "wide" if name == "wide16" else name))
            if name in ROUTES:
                mask = data["route"][:, ROUTES.index(name), j]
                assert torch.equal(answer[mask], selected(data, "full", j)[mask])
                assert torch.equal(answer[~mask], selected(data, "short", j)[~mask])
    assert seen == set(range(CAPACITY))
    with pytest.raises(ValueError):
        deploy(k, k, readers[0], x, 7122, params[0], "other")
