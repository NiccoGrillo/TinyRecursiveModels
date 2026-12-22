"""C6 synthetic CPU contracts. No optimizer or task data."""
import pytest
import torch
from torch import nn

from .c5_model import Writer as Earlier
from .c6_model import EnergyHead, Writer, openness


def fixture():
    with torch.random.fork_rng():
        torch.manual_seed(613)
        writer = Writer(8, 3, (3, 4))
        x, lag, z = torch.randn(3, 3, 12, 8)
        own = torch.randn(3, 12, 3, 3).softmax(-1)
        donors = torch.randn(3, 7, 12, 3, 3).softmax(-1).half()
    return writer, (x, lag, z, own), donors


def test_common_mask_and_ungated_control():
    writer, prefix, donors = fixture()
    full = writer.decide(*prefix, donors, "full")
    assert full.coeff.shape == (3, 12, 8) and full.gate.shape == (3,)
    assert ((full.gate > .3) & (full.gate < .7)).all()
    assert torch.equal(full.coeff, full.raw * full.gate[:, None, None])
    assert torch.equal(full.coeff, writer(*prefix, donors, "full"))
    changed = donors.roll(1, 0)
    alternative = writer.decide(*prefix, changed, "full")
    assert not torch.equal(full.raw, alternative.raw)
    assert not torch.equal(full.logit, alternative.logit)
    permuted = writer.decide(*prefix, donors[:, [2, 0, 3, 1, 6, 4, 5]], "full")
    for k in ("coeff", "logit"):
        torch.testing.assert_close(getattr(full, k), getattr(permuted, k))
    for arm in ("full", "private", "hide", "first4", "single", "endpoint"):
        initial = writer.decide(*prefix, donors, arm)
        c5 = Earlier.forward(writer, *prefix, donors, "private" if arm == "hide" else arm)
        assert torch.equal(initial.raw, c5)
        if arm == "full":
            continue
        poisoned = donors.clone()
        if arm == "endpoint":
            poisoned[..., :2, :] = torch.nan
        else:
            poisoned[:, {"first4": 4, "single": 1}.get(arm, 0):] = torch.nan
        replay = writer.decide(*prefix, poisoned, arm)
        for k in ("coeff", "logit"):
            assert torch.equal(getattr(initial, k), getattr(replay, k))

    def forbidden(*args):
        raise AssertionError("ungated policy executed the gate")
    handle = writer.gate.register_forward_pre_hook(forbidden)
    raw = writer.decide(*prefix, donors, "ungated")
    handle.remove()
    assert raw.logit is None and (raw.gate == 1).all()
    assert torch.equal(raw.coeff, full.raw)
    with pytest.raises(ValueError):
        writer(*prefix, donors, "unknown")
    with pytest.raises(ValueError):
        writer(*prefix, donors[:, :6], "private")


def test_mixed_closed_lane_preserves_native_energy_gradient():
    writer, prefix, donors = fixture()
    forced = torch.tensor([-4., 0., 4.])
    assert torch.equal(openness(forced), torch.tensor([0., .5, 1.]))
    hook = writer.gate.register_forward_hook(lambda *args: forced)
    action = writer.decide(*prefix, donors, "full")
    hook.remove()
    assert (action.coeff[0] == 0).all()
    assert torch.equal(action.coeff[2], action.raw[2])
    with torch.random.fork_rng():
        torch.manual_seed(511)
        head = EnergyHead(nn.Linear(8, 1), 8)
    z = prefix[2].detach().requires_grad_()
    native = head(z)
    plain, = torch.autograd.grad(native.sum(), z)
    head.coeff = action.coeff
    written = head(z)
    corrected, = torch.autograd.grad(written.sum(), z)
    assert torch.equal(written[0], native[0])
    assert torch.equal(plain[0], corrected[0])
    assert (plain[1:] != corrected[1:]).any()


def test_loss_through_applied_correction_reaches_both_heads():
    writer, prefix, donors = fixture()
    action = writer.decide(*prefix, donors, "full")
    # Auxiliary gate supervision must not steer the raw field indirectly.
    aux, = torch.autograd.grad(action.logit.sum(), writer.coefficients[-1].weight,
                               allow_unused=True, retain_graph=True)
    assert aux is None
    params = (writer.history.weight, writer.recipient.weight, writer.coefficients[-1].weight,
              writer.gate.embed[0].weight, writer.gate.where.weight, writer.gate.output.weight)
    grads = torch.autograd.grad(action.coeff.square().sum(), params)
    assert all(g.isfinite().all() and g.norm() > 0 for g in grads)
