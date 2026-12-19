"""Synthetic CPU fixtures for the memory circuit. No solver or dataset needed."""
import pytest
import torch

from experiments.prefix_memory.memory import Memory


def fixture(k=8, dtype=torch.float32):
    torch.manual_seed(20261219)
    m = Memory(24, 6)
    z = torch.randn(k, 2, 9, 24).to(dtype)
    x = torch.randn(1, 2, 9, 24).to(dtype).expand_as(z)
    p = torch.randn(k, 2, 9, 6).softmax(-1)
    role = torch.randn(k, 2, 8)
    return m, (z, x, p, role)


def parts(output):
    z, (state, prior), logits, gate = output
    return z, state, prior, logits, gate


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_anchor_gate_radius_and_forecast(dtype):
    m, args = fixture(dtype=dtype)
    z, state, prior, logits, gate = parts(m(*args))
    assert z.dtype == dtype and torch.equal(z[0], args[0][0])
    assert not torch.equal(z[1:], args[0][1:])
    assert gate.shape == (*z.shape[:-1], 1)
    assert not gate[0].any() and ((gate[1:] > 0) & (gate[1:] < 1)).all()
    assert state.abs().max() <= 1 and prior.shape == args[2].shape
    assert logits.dtype == torch.float32 and torch.equal(prior, logits.softmax(-1))
    torch.testing.assert_close(z.float().norm(dim=-1), args[0].float().norm(dim=-1),
                               rtol=.005 if dtype == torch.bfloat16 else 1e-6, atol=1e-6)
    off, _, _, disabled = m(*args, mode="off")
    assert torch.equal(off, args[0]) and not disabled.any()


def test_nested_widths_preserve_entire_history():
    m, args = fixture(32)

    def twice(k):
        z, x, p, role = (a[:k] for a in args)
        first, carry, _, _ = m(z, x, p, role)
        return parts(m(first, x, p.roll(1, -1), role, carry))

    full = twice(32)
    for k in (1, 2, 3, 4, 8, 16):
        for observed, expected in zip(twice(k), full):
            torch.testing.assert_close(observed, expected[:k], atol=2e-6, rtol=2e-5)
    assert torch.equal(twice(1)[0], args[0][:1])


@pytest.mark.parametrize("mode", ["full", "self"])
def test_exact_donor_graph_and_puzzle_isolation(mode):
    m, args = fixture()
    p = args[2].requires_grad_()
    result = m(*args, mode=mode)[0]
    for i in range(1, 8):
        g, = torch.autograd.grad(result[i, 0, 3, 2], p, retain_graph=True)
        allowed = torch.zeros_like(g[..., 0], dtype=torch.bool)
        allowed[i, 0, 3] = True
        if mode == "full":
            allowed[:1 << (i.bit_length() - 1), 0, 3] = True
        assert torch.equal(g.abs().sum(-1) > 0, allowed)


def test_misalignment_moves_only_received_evidence():
    m, args = fixture()
    normal = parts(m(*args))
    shifted = parts(m(*args, mode="misalign"))
    assert torch.equal(normal[1], shifted[1])  # private writer memory
    assert all(torch.equal(a[0], b[0]) for a, b in zip(normal, shifted))
    assert not torch.equal(normal[0][1:], shifted[0][1:])
    messages = m._incoming(normal[1], "full")
    misplaced = m._incoming(normal[1], "misalign")
    assert torch.equal(misplaced[1:], messages[1:].roll(3, dims=2))


def test_cross_changes_only_final_group_by_reassigning_previous_predictions():
    m, args = fixture()
    first = m(*args)
    assert all(torch.equal(a, b) for a, b in zip(parts(first), parts(m(*args, mode="cross"))))
    h, prior = first[1]
    prior_copy = prior.clone()
    alt_prior = torch.cat((prior[:4].roll(1, 0), prior[4:]))
    full = parts(m(*args, (h, prior)))
    cross = parts(m(*args, (h, prior), mode="cross"))
    reference = parts(m(*args, (h, alt_prior)))
    for actual, original, manual in zip(cross, full, reference):
        assert torch.equal(actual[:4], original[:4])
        torch.testing.assert_close(actual[4:], manual[4:])
    assert torch.equal(prior, prior_copy)
    assert torch.equal(cross[1], full[1])
    assert not torch.equal(cross[0][4:], full[0][4:])


def test_later_write_gradient_reaches_previous_forecast_and_sender():
    m, args = fixture()
    first, carry, logits, _ = m(*args)
    second = m(first, args[1], args[2].roll(1, -1), args[3], carry)[0]
    probe = (second[4:] * torch.randn_like(second[4:])).sum()
    derivatives = torch.autograd.grad(probe, (logits, *m.parameters()))
    assert derivatives[0][:4].abs().sum() > 0
    assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in derivatives)


def test_invalid_interventions_and_broadcast_carry_rejected():
    m, args = fixture()
    with pytest.raises(ValueError):
        m(*args, mode="unknown")
    with pytest.raises(ValueError):
        m(*args, carry=tuple(t[:1] for t in m(*args)[1]))
