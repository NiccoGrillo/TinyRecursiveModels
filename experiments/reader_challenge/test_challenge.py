"""Small synthetic CPU fixtures only. No fitting and no external inputs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ..answer_archive.reader import objective
from ..history_control.history import Control, plan
from .challenge import (BATCH, FIT_SEEDS, SHARDS, BANK, REFERENCE, batch, digest, outcomes, rate,
                        schedule_update, weight_id)
from .challengers import ARMS, DEEP, METHODS, NO_COUNTS, NO_ENERGY, Challenger, active_parameters, early


def fake():
    torch.manual_seed(42)
    x = torch.randint(0, 6, (3, 25))
    y = torch.randint(0, 6, (3, 24, 25))
    y[:, 1] = y[:, 0]
    e = 600 + 40*torch.randn(3, 24)
    e[:, 1] = e[:, 0] - 25
    h = torch.zeros((3, 24), dtype=torch.bool)
    h[0, :3] = True
    h[1] = True
    return x, y, e, h


@pytest.mark.parametrize("kind", ARMS)
def test_information_and_gradient(kind):
    x, y, e, h = fake()
    net = Challenger(kind, shape=(5, 5))
    initial = net(x, y, e)
    if kind not in NO_ENERGY:
        assert torch.equal(initial.choose(), e.argmin(1))
    with torch.no_grad():
        net.confidence[-1].weight.normal_(std=.2)
    d = net(x, y, e)
    assert d.keep[:, int(kind not in NO_ENERGY)].all()
    assert (~d.keep[:, int(kind in NO_ENERGY)]).all()
    if kind in NO_ENERGY:
        alt = net(x, y, torch.full_like(e, torch.nan))
        assert torch.equal(d.score, alt.score)
        assert torch.equal(d.keep, alt.keep)
    if kind in ("calibrated", "counts", "combined", "histogram"):
        perm = torch.randperm(25)
        assert torch.equal(d.score, net(x[:, perm], y[:, :, perm], e).score)
    if kind == "calibrated":
        assert torch.equal(d.score, net(x, y.flip(-1), e).score)
    loss, stats = objective(d, h)
    assert torch.isfinite(stats).all()
    loss.backward()
    for name, p in net.named_parameters():
        disabled = name == "frequency" and kind in NO_COUNTS or name == "cost" and kind in NO_ENERGY
        assert (p.grad is None) == disabled
        if not disabled:
            assert torch.isfinite(p.grad).all()
    if kind in DEEP:
        grad = net.confidence[0].weight.grad
        assert (grad[:, -6:].abs().sum() == 0).item() == (kind in NO_COUNTS)
        assert (grad[:, -7].abs().sum() == 0).item() == (kind in NO_ENERGY)
        assert net.stem.weight.grad.abs().sum() > 0
    if kind == "patch":
        assert net.patch[0].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("kind", METHODS)
def test_no_future_or_peer_features(kind):
    x, full, e, _ = fake()
    net = None
    if kind not in ("native", "mode"):
        net = (Control(kind, shape=(5, 5)) if kind == "private" else
               Challenger(kind, shape=(5, 5)))
        with torch.no_grad():
            net.confidence[-1].weight.normal_(std=.2)
        assert active_parameters(kind, net) > 0
    with pytest.raises(ValueError):
        early(kind, net, x, full, e)
    y, u = full[:, :8].contiguous(), e[:, :8].contiguous()
    rank, idx = early(kind, net, x, y, u)
    assert rank.shape == (3, 8) and idx.max() < 8
    w, v = y.clone(), u.clone()
    w[:, 2:] = w[:, 0:1].clone()
    v[:, 2:] += 1
    other = early(kind, net, x, w, v)[0]
    if kind != "mode":
        torch.testing.assert_close(rank[:, :2], other[:, :2], atol=1e-6, rtol=1e-6)
    if net is not None:
        torch.testing.assert_close(net(x, full, e).score[:, :8], rank, rtol=2e-6, atol=2e-6)


def test_alignment_and_fixed_anchors():
    x, y, e, _ = fake()
    args = x, y[:, :8], e[:, :8]
    assert torch.equal(early("native", None, *args)[1], e[:, :8].argmin(1))
    assert early("mode", None, *args)[1].tolist() == [1, 1, 1]
    h = np.random.default_rng(42).integers(0, 2, (BATCH, 8)).astype(bool)
    idx = np.random.default_rng(33).integers(0, 8, (BATCH, len(METHODS), 4), dtype=np.uint8)
    got = outcomes(idx, h)
    for i, a, b in np.ndindex(idx.shape):
        assert got[i, a, b] == h[i, idx[i, a, b]]
    idx[2, 0, 2] = 8
    with pytest.raises(ValueError):
        outcomes(idx, h)


def test_shared_draw_clock_transform():
    x = torch.arange(900).repeat(6, 1)
    y = x[:, None].expand(-1, 24, -1) + 1000*torch.arange(24)[None, :, None]
    e = torch.arange(24).repeat(6, 1)
    h = (e % 2).bool()
    h[0], h[1] = False, True
    seq = list(zip(range(5), plan(h, 17)))
    s = hashlib.sha256()
    for _, (step, rows, cols, g) in seq:
        assert len(cols) == (12 if step == 4 else 24)
        schedule_update(s, rows, cols, g)
        xx, yy, ee, hh = batch((x, y, e, h), rows, cols, g)
        assert torch.equal(yy, xx[:, None]+1000*ee[:, :, None])
        assert torch.equal(hh, h[rows][:, cols])
    assert rate(150) == .001 and rate(9600) == pytest.approx(.00008)


def test_pinned_source_and_initialization():
    root = Path(__file__).parent.parent
    jobs = root/"history_control/evidence/jobs"
    assert digest(root/"answer_archive/evidence/jobs/9673365/summary.json") == BANK
    assert digest(jobs/"9682669/done.json") == REFERENCE
    for job, expect in SHARDS.items():
        assert digest(jobs/job/"score.json") == expect
    done = json.loads((jobs/"9682669/done.json").read_text())
    for seed in FIT_SEEDS:
        r, = [f for f in done["fits"] if f["seed"] == seed and f["arm"] == "private"]
        for kind in DEEP:
            torch.manual_seed(seed+2768)
            assert weight_id(Challenger(kind)) == r["initialization"]
