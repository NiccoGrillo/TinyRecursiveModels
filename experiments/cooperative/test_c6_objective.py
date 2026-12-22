"""C6 sampling, supervision and empty-stratum tests on synthetic arrays."""
import math
from types import SimpleNamespace

import pytest
import torch

from . import c6_objective as o
from .c6_model import Decision, openness


def test_matched_schedule_and_strata_even_at_epoch_boundaries():
    v = torch.zeros(16, 7, dtype=torch.bool)
    v[-5:, 6] = True
    labels = torch.arange(16)[:, None]
    bank = dict(x=labels, y=labels, valid=v, p=labels, grid=labels,
                ids=520010 + labels[:, 0])
    counts = torch.zeros(16, dtype=torch.long)
    for (t, i, d), (s, j, e) in zip(o.plan(bank), o.plan(bank), strict=True):
        assert t == s and torch.equal(i, j) and d == e == o.DRAW_START + 20 * t
        assert i.numel() == len(i.unique()) == o.BATCH
        batch = o.sample(bank, i)
        assert batch["miss"].sum() == o.MISSES == 6
        assert torch.equal(batch["x"][:, 0], i)
        counts[i] += 1
    assert t == o.STEPS == 3600
    for group in (counts[:11], counts[11:]):
        assert group.max() - group.min() <= 1
    assert o.rate(200) == pytest.approx(.00035) and o.rate(t) == pytest.approx(.000035)
    with pytest.raises(ValueError):
        o.rate(0)
    with pytest.raises(ValueError):
        next(o.plan({"valid": v[:11]}))
    with pytest.raises(ValueError):
        next(o.plan({"valid": v[:, :6]}))
    bank["ids"][5] = bank["ids"][0]
    with pytest.raises(ValueError):
        next(o.plan(bank))


def fixture(gated=True):
    logp = torch.tensor([.1, .2, .7]).log().expand(4, 4, 3).clone().requires_grad_()
    teacher = torch.tensor([.5, .4, .1]).log().expand_as(logp).clone().requires_grad_()
    out = SimpleNamespace(logp=logp, intermediate=logp, grid=torch.full((4, 4), 2))
    ref = SimpleNamespace(logp=teacher, intermediate=teacher)
    raw = torch.ones(4, 4, 8)
    logits = torch.zeros(4, requires_grad=True) if gated else None
    gate = openness(logits) if gated else torch.ones(4)
    decision = Decision(raw * gate[:, None, None], raw, gate, logits)
    # Gained a new solution, failed together, lost original, already covered.
    ok = torch.tensor([True, False, False, False])
    previous = torch.tensor([False, False, True, False])
    batch = dict(miss=torch.tensor([True, True, True, False]),
                 y=torch.ones(4, 4, dtype=torch.long), grid=torch.zeros(4, 7, 4))
    return out, ref, decision, batch, "full" if gated else "ungated", ok, previous


def test_new_solution_credit_and_release_identity_on_matching_draw():
    args = fixture()
    out, ref, decision, batch, _, ok, previous = args
    loss, stats = o.objective(*args)
    # On a newly valid alternate route the learner retains its own answer.
    repair = -2.2 * (math.log(.7) + math.log(.2)) / 2
    identity = 2.2 * sum(q * math.log(q / p) for q, p in zip((.5, .4, .1), (.1, .2, .7)))
    assert stats["repair"].item() == pytest.approx(repair)
    assert stats["preserve"].item() == pytest.approx(identity)
    assert stats["retention"].item() == pytest.approx(identity)
    assert stats["bce"].item() == pytest.approx(math.log(2))
    assert loss.item() == pytest.approx(.55 * repair + .45 * identity + .25 * math.log(2))
    assert all(v.shape == () and not v.requires_grad for v in stats.values())
    batch["grid"].fill_(2)  # no imitation target from the protected grid
    batch["y"][2:] = 0  # no label gradient on preserve or covered cases
    assert torch.equal(loss, o.objective(out, ref, decision, batch, "private", ok, previous)[0])
    loss.backward()
    assert ref.logp.grad is None
    assert out.logp.grad[0, 0, 2] < 0 and out.logp.grad[1, 0, 1] < 0
    assert out.logp.grad[0, 0, 1] == out.logp.grad[1, 0, 2] == 0
    # The bonus for a genuine gain exceeds the base opening incentive.
    g = decision.logit.grad
    assert g[0] < g[1] < 0 < g[2] and g[3] == 0


def test_ungated_loss_and_contract():
    args = fixture(False)
    loss, stats = o.objective(*args)
    assert stats["bce"] == 0 and stats["gate"] == 1
    assert o.objective(*fixture())[0].item() - loss.item() == pytest.approx(.25 * math.log(2))
    with pytest.raises(ValueError):
        o.objective(*args[:4], "private", *args[-2:])
    with pytest.raises(ValueError):
        o.objective(*args[:-1], args[-1][:, None])


@pytest.mark.parametrize("release_valid", [True, False])
def test_no_gains_and_clipped_gate_keep_finite_corrective_gradient(release_valid):
    out, ref, d, batch, arm, ok, previous = fixture()
    logits = torch.full((4,), 6. if release_valid else -6., requires_grad=True)
    gate = openness(logits)
    assert (gate == float(release_valid)).all()
    decision = Decision(d.raw * gate[:, None, None], d.raw, gate, logits)
    previous.fill_(release_valid)
    ok.fill_(False)
    batch["miss"].fill_(True)
    loss, stats = o.objective(out, ref, decision, batch, arm, ok, previous)
    assert torch.isfinite(loss) and stats["retention"] == 0
    assert stats["repair" if release_valid else "preserve"] == 0
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert (logits.grad > 0).all() if release_valid else (logits.grad < 0).all()
