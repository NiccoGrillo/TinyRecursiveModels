"""Synthetic tests only. Model fitting and data evaluation require Isambard."""
from types import SimpleNamespace
import torch

from .panel import Grid, Scalar, WORK, baselines, generate, probabilities
from .run import draw, grade
from ..answer_archive.reader import objective


class Trace:
    config = SimpleNamespace(halt_max_steps=16)

    def __init__(self):
        self.trace = []

    def initial(self, b):
        return 0

    def step(self, state, b):
        x = b["inputs"]
        self.trace.append((state, x.clone()))
        z = torch.zeros(*x.shape, 11)
        z[..., 2] = 4.
        z[:, 1, 3] = 3.9
        return state+1, z

    def q_logit(self, state):
        return torch.full((2,), float(state))


def example(serial=False):
    x = torch.ones(2, 81, dtype=torch.uint8)
    x[:, 0] = 7
    model = Trace()
    p, extra = generate(model, x, serial=serial)
    return model, p, extra


def test_forks():
    model, p, _ = example()
    assert len(model.trace) == WORK == 26
    changes = [(s, int(x[0, 1])) for s, x in model.trace if not torch.equal(x, p.x)]
    assert changes == [(s, k) for s in (6, 10, 14) for k in (2, 3)]
    assert all((x[:, 0] == 7).all() for s, x in model.trace)
    assert p.features[0, :, 2].tolist() == [6, 8, 8, 10, 12, 12, 14, 16, 16]
    assert (p.grids == 2).all()  # never project onto clues
    model, long, extra = example(True)
    assert len(model.trace) == 38 and set(extra) == {16, 26}
    assert torch.equal(p.grids, long.grids) and torch.equal(p.features, long.features)


def test_decisions():
    _, p, _ = example()
    p.grids[0, 1] = 3
    labels = (p.grids == 3).all(-1)
    assert not grade(baselines(p)["vote"], labels).any()
    assert torch.allclose(probabilities(torch.tensor([0., -1., 1.])), torch.tensor([2., 1., 4.])/7)
    for cls in (Grid, Scalar):
        reader = cls()
        result = reader(p)
        assert result.keep.sum() == 3
        objective(result, labels)[0].backward()
        assert any(w.grad is not None and w.grad.abs().sum() > 0 for w in reader.parameters())
        original = result.score[:, 0].clone()
        other = p.rows(torch.arange(2))
        other.grids[:, 2:] = 4
        torch.testing.assert_close(reader(other).score[:, 0], original)
    aug, valid = draw(p, labels, torch.tensor([0]), torch.Generator().manual_seed(17))
    assert torch.all(aug.x[:, 1:] == 1) and torch.all(aug.x[:, 0] >= 2)
    assert torch.all((aug.grids != aug.grids[:, :1]).any(-1) == valid)
