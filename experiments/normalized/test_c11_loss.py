"""Synthetic, independent accounting for the C11 training objective."""
import math

import pytest
import torch

from .c11_loss import log_probs, objective


def binary(values):
    p = torch.tensor(values, dtype=torch.float32)
    return torch.stack((p, 1 - p), -1).log().requires_grad_()


def example():
    # Covered by a donor, protected miss but native hit, and all-native miss.
    # In the last puzzle only altered slot 1 is exact. Slot 0 has lower NLL.
    a = binary([[[.7, .8], [.4, .9], [.7, .2], [.4, .3]],
                [[.3, .7], [.8, .8], [.2, .3], [.2, .6]],
                [[.49, .99], [.51, .51], [.3, .2], [.1, .2]]])
    n = binary([[[.2, .3]] * 4, [[.9, .8], [.1, .4], [.2, .6], [.75, .8]],
                [[.1, .4]] * 4])
    y = torch.zeros(3, 2, dtype=torch.long)
    p = torch.tensor([[[0, 0], [1, 0], [1, 1], [1, 1]],
                      [[1, 0], [0, 1], [1, 1], [1, 1]],
                      [[1, 0], [1, 0], [1, 1], [1, 1]]], dtype=torch.uint8)
    return a, y, p, n


def test_stablemax_native_forward_backward():
    x = torch.tensor([[-100., -1., -.01, 0., 1., 2.]], requires_grad=True)
    u = x.double()
    s = torch.where(u < 0, 1 / (1 - u + 1e-30), u + 1)
    reference = (s / s.sum(-1, keepdim=True)).log().float()
    actual = log_probs(x)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    ga, = torch.autograd.grad(actual.sum(), x)
    gr, = torch.autograd.grad(reference.sum(), x)
    torch.testing.assert_close(ga, gr)
    assert torch.isfinite(ga).all() and (ga != 0).all()


def test_control_ignores_all_teacher_outputs_and_reports_actual_scale():
    a, y, p, n = example()
    loss, stats = objective(a, y, p, n, False, 0.)
    expected = -a[..., 0].mean()
    torch.testing.assert_close(loss, expected)
    other, _ = objective(a, y, 1 - p, n.flip(-1), False, 1.)
    torch.testing.assert_close(loss, other)
    assert set(stats) == {"ordinary", "effective", "weight", "mass", "temperature"}
    assert all(v.shape == () and not v.requires_grad for v in stats.values())
    assert stats["weight"] == 1 and stats["temperature"] == 16
    assert float(stats["mass"]) == pytest.approx(2/3)
    loss.backward()
    assert n.grad is None
    torch.testing.assert_close(a.grad[..., 0], torch.full_like(a[..., 0], -1/24))
    assert not a.grad[..., 1].any()


def test_team_matches_hand_computed_strata_and_native_kl():
    a, y, p, n = example()
    loss, stats = objective(a, y, p, n, True, .25)
    per_board = (-a.detach()[..., 0].sum(-1).mean(-1)).tolist()

    def kl(q, r):
        return q * math.log(q / r) + (1 - q) * math.log((1 - q) / (1 - r))

    keep0 = -math.log(.3 * .7) + .5 * (kl(.9, .3) + kl(.8, .7))
    keep3 = -math.log(.2 * .6) + .5 * (kl(.75, .2) + kl(.8, .6))
    # Donors miss 4/4 and 2/4 cells respectively. Only the exact A gets repair credit.
    repair = 32 * math.log1p(-(3 + 1.5) * math.log(.51) / 32)
    team = (per_board[0] + 4 * (keep0 + keep3) / 2 + 4 * repair) / 9
    expected = .5 * (sum(per_board) / 3 + team) / 2
    assert loss.item() == pytest.approx(expected)
    assert stats["effective"].item() == pytest.approx(expected)
    assert stats["ordinary"].item() == pytest.approx(sum(per_board) / 6)
    assert stats["mass"].item() == pytest.approx(.5 * (2/3 + 8/9))
    assert stats["temperature"] == 13 and stats["weight"] == 3
    assert all(v.shape == () and not v.requires_grad for v in stats.values())
    loss.backward()
    assert n.grad is None
    # Slots not receiving special credit keep the ordinary half-gradient.
    assert a.grad[2, 0, 0, 0].item() == pytest.approx(-1/48)
    assert a.grad[2, 1, 0, 0] < a.grad[2, 0, 0, 0]
    assert a.grad[1, 1, 0, 0].item() == pytest.approx(-1/48)
    assert a.grad[1, 0, 0, 0] < a.grad[1, 1, 0, 0]
    assert a.grad[1, 0, 0, 1] < 0 and a.grad[1, 1, 0, 1] == 0


@pytest.mark.parametrize("progress,temp", [(0., 16.), (1., 4.)])
def test_soft_assignment_uses_detached_whole_board_nll(progress, temp):
    # No exact A. Assignment uses ordinary NLL even when emphasis differs.
    a = binary([[[.2, .9], [.7, .1], [.02, .7], [.4, .3]]])
    native = binary([[[.15, .12]] * 4])
    _, y, p, _ = example()
    loss, _ = objective(a, y[-1:], p[-1:], native, True, progress)
    nll = -a.detach()[0, :, :, 0]
    probs = [math.exp(-sum(row)/temp) for row in nll.tolist()]
    r = torch.tensor([v/sum(probs) for v in probs])
    w = torch.tensor([3., 1.5])
    cost = (r[:, None] * nll * w).sum()
    slope = 1/(1+cost/32)
    expected = -(.25 + slope * r[:, None] * w) / 4
    loss.backward()
    torch.testing.assert_close(a.grad[0, :, :, 0], expected)
    assert not a.grad[..., 1].any()


def test_invariant_to_donor_order_and_joint_native_altered_permutation():
    a, y, p, n = example()
    perm = [1, 3, 0, 2]
    val = objective(a, y, p, n, True, .5)[0]
    shuffled = objective(a[:, perm], y, p.flip(1), n[:, perm], True, .5)[0]
    broken = objective(a[:, perm], y, p, n, True, .5)[0]
    torch.testing.assert_close(val, shuffled)
    assert not torch.isclose(val, broken)


def test_single_native_rescue_and_all_covered():
    a = binary([[[.2, .2]] * 4])
    n = binary([[[.1, .4], [.95, .98], [.4, .99], [.3, .4]]])
    y = torch.zeros(1, 2, dtype=torch.long)
    p = torch.zeros(1, 4, 2, dtype=torch.long)
    covered, stats = objective(a, y, p, n, True, .5)
    torch.testing.assert_close(covered, -a[..., 0].mean())
    assert stats["mass"] == 0
    miss, stats = objective(a, y, p+1, n, True, .5)
    miss.backward()
    assert stats["mass"] == 1
    assert a.grad[0, :, :, 0].abs().sum(1).argmax().item() == 1
    assert n.grad is None


def test_full_size_outliers_equal_responsibilities_and_empty_hit_sets():
    x = torch.tensor([-1e4, -1., 0., 1., -1e4, 1e4], dtype=torch.bfloat16)
    x = x.expand(2, 4, 900, 6).clone().requires_grad_()
    a = log_probs(x)
    assert a.dtype == torch.float32 and torch.isfinite(a).all()
    p = torch.full((2, 4, 900), 5, dtype=torch.int32)
    y = torch.zeros((2, 900), dtype=torch.long)
    loss, stats = objective(a, y, p, a.detach(), True, 1.)
    assert torch.isfinite(loss) and stats["ordinary"] > loss > .5 * stats["ordinary"]
    loss.backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    torch.testing.assert_close(x.grad, x.grad[:, :1].expand_as(x))


def test_input_contract():
    a, y, p, n = example()
    for data in ((a.half(), y, p, n), (a, y.float(), p, n),
                 (a, y, p[:, :3], n), (a, y, p, n[..., :1])):
        with pytest.raises(ValueError):
            objective(*data, True, .4)
    for team, t in ((1, .5), (True, -.01), (True, 1.1), (False, math.nan)):
        with pytest.raises(ValueError):
            objective(a, y, p, n, team, t)
    with pytest.raises(ValueError):
        log_probs(y)
