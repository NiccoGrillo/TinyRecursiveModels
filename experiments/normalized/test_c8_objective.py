"""C8 scalar and derivative checks with synthetic CPU inputs only."""
import math

import pytest
import torch

from experiments.normalized.c8_objective import adjustment


def example():
    a = torch.linspace(.01, .05, 32, dtype=torch.float64)
    b = a.flip(0) + .002
    ce = torch.cat((a, b)).requires_grad_()
    # 8 hits in both, 4 only A, 12 only B, 8 simultaneous misses.
    i = torch.arange(32)
    return ce, torch.cat((i < 12, (i >= 4) & (i < 24)))


def normalized(metrics):
    # EBR divides all keys ending in 'loss' by global_batch_size.
    assert all(k.endswith("_loss") and x.ndim == 0 and not x.requires_grad
               and torch.isfinite(x) for k,x in metrics.items())
    return {k[3:-5]: x.item()/64 for k,x in metrics.items()}


@pytest.mark.parametrize("step,paired", [(0,True), (1,True), (1000,True), (3000,False), (50000,False)])
def test_warmup_and_uniform_preserve_native_value_and_derivative(step, paired):
    ce, ok = example()
    delta, metrics = adjustment(ce, ok, step, paired)
    assert delta.ndim == 0 and delta == 0
    total = ce.sum()+delta
    assert total == ce.sum()
    grad, = torch.autograd.grad(total, ce)
    torch.testing.assert_close(grad, torch.ones_like(grad), atol=0, rtol=0)
    m = normalized(metrics)
    assert m["weight"] == m["delta"] == 0
    assert m["grad_a"] == m["grad_b"] == .5
    assert m["entropy"] == pytest.approx(1.)


@pytest.mark.parametrize("step,w", [(1001,.5/4000), (3000,.25), (5000,.5), (50000,.5)])
def test_matches_independent_normalized_softmin_and_endpoint_coefficients(step, w):
    ce, ok = example()
    delta, metrics = adjustment(ce, ok, step, True)
    temperature = 4/900
    pair = ce.reshape(2,32)
    best = -temperature * (torch.logsumexp(-pair/temperature, 0) - math.log(2.))
    expected = ((1-w)*pair.mean(0) + w*best).mean()
    total = (ce.sum()+delta)/64
    torch.testing.assert_close(total, expected, atol=1e-14, rtol=1e-12)
    grad, = torch.autograd.grad(total, ce)
    share = (1-w)*.5 + w*torch.softmax(-pair/temperature, 0)
    torch.testing.assert_close(grad, share.flatten()/32, atol=1e-14, rtol=1e-12)
    m = normalized(metrics)
    assert m["weight"] == pytest.approx(w)
    assert m["delta"] == pytest.approx(delta.detach().item()/64)
    assert m["grad_a"] == pytest.approx(share[0].mean().item())
    assert m["grad_b"] == pytest.approx(share[1].mean().item())
    assert m["grad_a"] + m["grad_b"] == pytest.approx(1.)
    assert m["soft_entropy"] < m["entropy"] <= 1.


def test_tied_roles_do_not_change_loss_or_gradient_and_metrics_use_all_pairs():
    _, ok = example()
    ce = torch.full((64,), .42, requires_grad=True)
    delta, metrics = adjustment(ce, ok, 5000, True)
    assert delta == 0
    grad, = torch.autograd.grad(delta, ce)
    assert not grad.any()
    m = normalized(metrics)
    assert (m["correct_a"], m["correct_b"]) == (12/32,20/32)
    assert (m["unique_a"], m["unique_b"]) == (4/32,12/32)
    assert (m["both_miss"], m["both_hit"]) == (8/32,8/32)
    assert m["entropy"] == pytest.approx(1.) and m["soft_entropy"] == pytest.approx(1.)


@pytest.mark.parametrize("dtype", [torch.float32,torch.float64,torch.bfloat16])
def test_extreme_gaps_are_finite_and_losing_role_keeps_half_native_weight(dtype):
    ce = torch.cat((torch.zeros(32),torch.full((32,),100.))).to(dtype).requires_grad_()
    delta, metrics = adjustment(ce, torch.zeros(64,dtype=torch.bool), 5001, True)
    assert torch.isfinite(delta) and delta < 0
    grad, = torch.autograd.grad(ce.float().sum()+delta, ce)
    torch.testing.assert_close(grad[:32], torch.full_like(grad[:32],1.5))
    torch.testing.assert_close(grad[32:], torch.full_like(grad[32:],.5))
    m = normalized(metrics)
    assert m["grad_a"] == .75 and m["grad_b"] == .25
    assert m["soft_entropy"] == 0 and m["entropy"] == pytest.approx(.8112781245)


def test_swapping_roles_swaps_diagnostics_and_correctness_never_changes_objective():
    ce, ok = example()
    delta, metrics = adjustment(ce, ok, 3000, True)
    reverse, flipped = adjustment(ce.roll(32), ok.roll(32), 3000, True)
    torch.testing.assert_close(delta, reverse)
    m, f = normalized(metrics), normalized(flipped)
    for name in ("grad", "correct", "unique"):
        assert m[name+"_a"] == pytest.approx(f[name+"_b"])
    assert torch.equal(delta, adjustment(ce, ~ok, 3000, True)[0])


def test_reject_unpaired_rows_flags_and_schedule():
    ce, ok = example()
    for c, a, step, paired in [(ce[:32],ok[:32],1,True), (ce,ok.int(),1,True),
                               (ce.long(),ok,1,True), (ce,ok,-1,True), (ce,ok,1,"paired")]:
        with pytest.raises(ValueError):
            adjustment(c,a,step,paired)
