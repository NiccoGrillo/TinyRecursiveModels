"""Synthetic CPU contracts for a single specialist. No solver or dataset needed."""
import pytest
import torch

from experiments.normalized.roles_model import (
    ARMS, PRIORITY, READS, WRITES, Writer, objective, project, readout_lift, weights,
)


def inputs(shape=(12, 12), vocab=6, width=8):
    h, w = shape
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(811)
        model = Writer(vocab, shape, width)
        tokens = torch.randint(vocab, (2, h*w), dtype=torch.int32)
        probs = torch.randn(2, h*w, len(READS), vocab).softmax(-1)
        decoder = torch.randn(vocab, 24)
    return model, tokens, probs, decoder


def test_default_board_and_protocol():
    assert READS == (7, 14, 21) and WRITES == (21, 35)
    assert ARMS == ("targeted", "shuffled", "ordinary") and PRIORITY == 8.
    model = Writer()
    x = torch.zeros(1, 900, dtype=torch.uint8)
    p = torch.full((1, 900, 3, 6), 1/6)
    b = model(x, p)
    assert b.shape == (1, 900, 6) and b.dtype == torch.float32
    assert 0 < b.abs().max() <= 2
    torch.testing.assert_close(b.sum(-1), torch.zeros(1, 900), atol=1e-6, rtol=0)


def test_one_layout_has_no_access_to_other_layouts_and_uses_each_read():
    model, x, p, _ = inputs((9, 10), 4)
    baseline = model(x, p)
    assert torch.allclose(model(x[:1], p[:1]), baseline[:1], atol=2e-6)
    changed = model(x.flip(0), p.flip(0))
    torch.testing.assert_close(changed, baseline.flip(0))
    model.eval()
    torch.testing.assert_close(model(x, p), baseline)
    assert not torch.allclose(model(x.flip(0), p), baseline)
    for t in range(3):
        q = p.clone()
        q[1, :, t] = q[1, :, t].flip(-1)
        after = model(x, q)
        torch.testing.assert_close(after[0], baseline[0])
        assert not torch.allclose(after[1], baseline[1])


def test_lift_matches_linear_potential_and_survives_latent_rotation():
    model, x, p, w = inputs()
    w = w.bfloat16()
    b = model(x, p)
    u = project(b, w)
    assert u.dtype == torch.float32
    torch.testing.assert_close(u @ w.float().T, b)
    # Force from the scalar potential, independent of z.
    z = torch.ones_like(u, requires_grad=True)
    coef = b @ torch.linalg.inv(w.float() @ w.float().T)
    energy = -(coef * (z @ w.float().T)).sum()
    grad, = torch.autograd.grad(energy, z)
    torch.testing.assert_close(u, -grad)
    # Changing the coordinate system of a hidden state rotates the displacement with it.
    basis = torch.linalg.qr(torch.cat([w.float().T, torch.eye(w.shape[1])], 1)).Q
    torch.testing.assert_close(project(b, w.float() @ basis), u @ basis)
    # A zero write preserves even the rounded state bitwise.
    native = u.detach().bfloat16()
    assert torch.equal((native.float()+project(b*0, w)).bfloat16(), native)


def test_gradient_flows_to_writer_only_through_a_shared_twice_applied_lift():
    model, x, p, w = inputs()
    p.requires_grad_()
    w.requires_grad_()
    lift = readout_lift(w)
    assert not lift.requires_grad
    b = model(x, p)
    pulse = b @ lift
    # A tiny differentiable surrogate for two separated native continuations.
    z = (pulse.tanh() + pulse).tanh()
    logp = (z @ w.detach().T).log_softmax(-1)
    loss = objective(logp, x, torch.tensor([True, False]), "targeted")
    loss.backward()
    assert p.grad is None and w.grad is None
    for param in model.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().max() > 0


def test_priority_and_shuffled_control_match_marginal_weight_exactly():
    missed = torch.tensor([False, True, False, False])
    pi = torch.tensor([1, 0, 3, 2])
    expected = torch.tensor([1., 8., 1., 1.])/11
    targeted = weights(missed, "targeted", pi)
    shuffled = weights(missed, "shuffled", pi)
    torch.testing.assert_close(targeted, expected)
    torch.testing.assert_close(shuffled, expected[pi])
    torch.testing.assert_close(weights(missed, "ordinary", pi), torch.full((4,), .25))
    assert targeted[missed].sum() > shuffled[missed].sum()
    for flag in (True, False):
        for arm in ARMS:
            torch.testing.assert_close(weights(torch.full_like(missed, flag), arm, pi),
                                       torch.full((4,), .25))


@pytest.mark.parametrize("arm", ARMS)
def test_weighted_loss_scores_every_token_and_uses_only_training_references(arm):
    miss = torch.tensor([True, False, False])
    pi = torch.tensor([2, 0, 1])
    target = torch.tensor([[2, 0], [1, 2], [1, 2]], dtype=torch.uint8)
    logits = torch.arange(18).reshape(3, 2, 3).float()**.5
    logp = logits.log_softmax(-1).requires_grad_()
    loss = objective(logp, target, miss, arm, pi, priority=3.)
    w = weights(miss, arm, pi, priority=3.)
    nll = torch.stack([-(logp[i, 0, target[i, 0].item()] + logp[i, 1, target[i, 1].item()])/2
                       for i in range(3)])
    torch.testing.assert_close(loss, w @ nll)
    grad, = torch.autograd.grad(loss, logp)
    correct = torch.nn.functional.one_hot(target.long(), 3)
    torch.testing.assert_close(grad, -w[:, None, None] * correct / 2)


def test_rejects_misaligned_inputs_rank_loss_and_malformed_controls():
    model, x, p, w = inputs()
    with pytest.raises(ValueError):
        model(x, p[:, :, :2])
    with pytest.raises(ValueError):
        model(x[:, :-1], p[:, :-1])
    with pytest.raises(ValueError):
        readout_lift(torch.zeros_like(w))
    with pytest.raises(ValueError):
        project(p[:, :, -1], w[:-1])
    miss = torch.tensor([True, False])
    for pi in (None, torch.tensor([1, 1]), torch.tensor([1, 2]), torch.tensor([0.0, 1.0])):
        with pytest.raises(ValueError):
            weights(miss, "shuffled", pi)
    with pytest.raises(ValueError):
        weights(miss.float(), "targeted")
    with pytest.raises(ValueError):
        weights(miss, "unknown")
    with pytest.raises(ValueError):
        objective(p[:, :, -1].log(), x, miss[:1], "ordinary")
