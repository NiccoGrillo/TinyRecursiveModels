"""Small synthetic CPU fixtures. No learned checkpoints, benchmark data or training."""
import numpy as np
import pytest
import torch

from ..answer_archive.reader import Reader
from .adaptive import (BATCH, EXTEND, METHODS, ROUTES, Bank, allocate, collect_batch,
                       columns, compact_tail, deploy, finish, prefix, read, route, summarize)


class Dummy:
    def __init__(self):
        self.shapes = []

    def input_embeddings(self, tokens):
        return torch.nn.functional.one_hot(tokens, 6).float()

    def decode(self, z):
        return z

    def fresh(self, base, x):
        return torch.randn_like(x)

    def energy(self, base, z, x):
        return (x-z).square().sum((1, 2)) + 600

    def step(self, base, z, x, eps):
        self.shapes.append(len(z))
        return .91*z + .03*x + eps


def toy():
    torch.manual_seed(188)
    x = torch.randint(0, 6, (BATCH, 16))
    readers = []
    for _ in range(4):
        model = Reader("private", shape=(4, 4), width=8, channels=4)
        torch.nn.init.normal_(model.confidence[-1].weight, std=.35)
        readers.append(model.eval())
    return Dummy(), x, readers


def native(k, tokens, seed):
    x = k.input_embeddings(tokens).repeat(8, 1, 1)
    torch.manual_seed(seed)
    z = torch.randn_like(x)
    torch.manual_seed(seed+1)
    for _ in range(30):
        z = k.step(k, z, x, .4*torch.randn_like(z))
    a, b = z.chunk(2)
    for _ in range(12):
        ea, eb = [.4*torch.randn_like(t.unflatten(0, (4, BATCH))).flatten(0, 1)
                  for t in (a, b)]
        a, b = k.step(k, a, x[:len(a)], ea), k.step(k, b, x[:len(a)], eb)
    return torch.cat((a, b))


@torch.no_grad()
def test_native_noise_subsets_and_real_compaction():
    k, x, _ = toy()
    seed = 1261
    state, start = prefix(k, k, x, seed)
    assert torch.equal(state.z, native(k, x, seed))
    full = finish(k, k, state, start)
    ids = torch.tensor([2, 4, 9, 12, 14])
    k.shapes.clear()
    compact = compact_tail(k, k, state, start, ids)
    assert k.shapes == ([8*EXTEND]*30 + [4*EXTEND]*24)*3
    assert torch.equal(compact.e, full.e[ids]) and torch.equal(compact.y, full.y[ids])
    for width in (4, 16):
        _, block = prefix(k, k, x, seed, width)
        n = min(8, width)
        assert torch.equal(block.e[:, :n], start.e[:, :n])
        assert torch.equal(block.y[:, :n], start.y[:, :n])
        if width == 16:
            assert not torch.equal(block.y[:, :8], block.y[:, 8:])


@torch.no_grad()
def test_standalone_choices_and_diagnostics():
    k, x, readers = toy()
    obs = collect_batch(k, k, readers, x, 364353)
    assert obs["grids"].shape == (BATCH, 128, 16)
    assert (obs["route"].sum(0) == EXTEND).all()
    for name in ("score_choice_changed", "score_route_changed", "compact_grid_delta",
                 "compact_choice_delta", "compact_answer_delta", "width_grid_delta"):
        assert not obs[name].any()
    assert obs["score_delta"].max() < 1.e-5
    for i, method in enumerate(METHODS):
        for j in (0, 3):
            idx = torch.tensor(columns(method, j))[obs["choice"][:, i, j].long()]
            chosen = obs["grids"][torch.arange(BATCH), idx]
            assert torch.equal(chosen, deploy(k, k, readers[j], x, 364353, method))
    flags = (obs["grids"][:, :, 0] == 2).numpy()
    summary = summarize({key: flags for key in ("strict", "shortest", "exact")},
                        obs["choice"].numpy(), obs["route"].numpy())
    assert summary["strict"].shape == (BATCH, len(METHODS), 4)
    for i, name in enumerate(ROUTES):
        mid = METHODS.index(name)
        for key in ("strict", "available"):
            assert np.array_equal(summary[key][:, mid], np.where(
                obs["route"][:, i].numpy(), summary[key][:, 2], summary[key][:, 0]))


@torch.no_grad()
def test_ties_and_no_future_scores():
    k, x, readers = toy()
    assert allocate(torch.ones(16)).tolist() == [0, 1, 2, 3, 4]
    _, first = prefix(k, k, x, 150)
    d = read(readers[0], x, first, 8, 42)
    assert len(route(first, d, d.choose(), "reader")) == 5
    for name in ROUTES:
        extra = Bank(torch.zeros_like(first.e), first.y)
        with pytest.raises(ValueError):
            route(first.append(extra), d, d.choose(), name)
    with pytest.raises(ValueError):
        allocate(torch.ones(15))


def test_halted_choice_must_equal_early():
    n = BATCH
    outcomes = {key: np.zeros((n, 128), dtype=bool) for key in ("strict", "shortest", "exact")}
    choices = np.zeros((n, len(METHODS), 4), dtype=np.uint8)
    masks = np.zeros((n, 2, 4), dtype=bool)
    masks[:5] = True
    choices[11, METHODS.index("energy"), 0] = 9
    with pytest.raises(ValueError, match="unavailable"):
        summarize(outcomes, choices, masks)
