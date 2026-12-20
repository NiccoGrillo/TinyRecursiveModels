"""Synthetic-only tests. No data membership lookup, evaluation IDs or training."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from ..grid_reader.panel import generate
from .policies import (COUNTS, METHODS, RANDOM, generator, proposals, random_branch,
                       solve, symmetry)
from .run import grade, panels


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
        return torch.full((len(self.trace[-1][1]),), float(state))


def fixture():
    x = torch.ones(8, 81, dtype=torch.uint8)
    x[:, 0] = 7
    return x


@pytest.mark.parametrize("name", METHODS)
def test_budget_and_deploy(name):
    x, solver = fixture(), Trace()
    p = proposals(solver, x, name, 1111)
    count, work, depth = COUNTS[name]
    assert p.grids.shape == (len(x), count, 81)
    assert len(solver.trace) == work
    assert max(t+1 for t, _ in solver.trace) == depth
    assert p.features.isfinite().all()
    ref = p.grids[torch.arange(len(x)), p.features[..., 0].argmax(1)]
    single = Trace()
    assert torch.equal(solve(single, x, name, 1111), ref)
    assert len(single.trace) == work


def test_original_vs_alternating_intervention():
    x, solver = fixture(), Trace()
    original = generate(Trace(), x)[0]
    assert torch.equal(proposals(solver, x, "uncertainty", 7711).grids, original.grids)
    def edits(net):
        shifts = []
        for i, (t, a) in enumerate(net.trace):
            if not torch.equal(a, x):
                assert torch.equal(a[:, :1], x[:, :1])
                assert (a != x).sum() == len(x)
                assert torch.equal(net.trace[i+1][1], x)
                shifts.append((t, int(a[0, 1])))
        return shifts
    assert edits(solver) == [(6, 2), (6, 3), (10, 2), (10, 3), (14, 2), (14, 3)]
    alt = Trace()
    proposals(alt, x, "alternating", 7711)
    assert edits(alt) == [(6, 2), (8, 3), (10, 2), (12, 3), (14, 2)]


def test_random_site_is_blank_and_both_digits_at_same_position():
    x = fixture()
    x[:, 31:] = 8
    p = torch.rand(len(x), 81, 11, generator=generator(x, 87))
    a, b = random_branch(x, p, generator(x, 3344))
    c, d = random_branch(x, p, generator(x, 3344))
    assert torch.equal(a, c) and torch.equal(b, d)
    changes = a != x
    assert (changes.sum(1) == 1).all() and torch.equal(changes, b != x)
    assert (x[changes] == 1).all()
    top = p[..., 2:].topk(2).indices[changes]+2
    assert torch.equal(a[changes], top[:, 0]) and torch.equal(b[changes], top[:, 1])
    assert changes.float().argmax(1).unique().numel() > 1


def test_invert_restatement_and_preserve_units():
    x = fixture()
    transform = symmetry(x, 12)
    duplicate = symmetry(x, 12)
    assert torch.equal(transform.digits, duplicate.digits)
    assert torch.equal(transform.positions, duplicate.positions)
    assert torch.equal(transform.digits[:, :2], torch.tensor([0, 1]).expand(len(x), -1))
    # Synthetic standard completed pattern used only to test permutation validity.
    y = torch.tensor([2+(i*3+i//3+j) % 9 for i in range(9) for j in range(9)],
                     dtype=torch.uint8).expand_as(x)
    z = transform.apply(y).reshape(-1, 9, 9)
    boxes = z.view(-1, 3, 3, 3, 3).transpose(2, 3).reshape(-1, 9, 9)
    for units in (z, z.transpose(1, 2), boxes):
        assert torch.equal(units.sort(2).values, torch.arange(2, 11).expand_as(units))
    panel = torch.stack((transform.apply(x), z.flatten(1), transform.apply(y*0)), 1)
    assert torch.equal(transform.invert(panel), torch.stack((x, y, y*0), 1))
    assert not torch.equal(z.flatten(1), y)


def test_controlled_trajectory_diversity_and_grading():
    x = fixture()
    pack = panels(Trace(), x, 1111)
    ref = pack["board_archive"]
    assert torch.equal(pack["board_serial16"][:, 0], ref[:, 15])
    assert torch.equal(pack["board_serial26"][:, 0], ref[:, 25])
    for name in (*RANDOM, "uncertainty"):
        assert torch.equal(pack["board_"+name][:, ::3], ref[:, [5, 9, 13]])
    records = {k: v.numpy() for k, v in pack.items()}
    y = np.full((len(x), 81), 2)
    y[:, 0] = 7
    fl = grade(records, y)
    assert not fl["hit_uncertainty"].any()  # A wrong clue survives without projection.
    assert not any(k.startswith("board") for k in fl)
