"""Synthetic CPU fixtures. No EBR, fitted readers, or benchmark data."""

from collections import Counter

import pytest
import torch

from experiments.answer_archive.reader import Decision, representatives
from experiments.source_diversity import engine


class Base:
    def __init__(self, shift):
        self.shift = shift

    def input_embeddings(self, x):
        return torch.stack((x.float() + self.shift, -x.float()), -1)

    def decode(self, z):
        return z


class Ops:
    def __init__(self, drift=False):
        self.shapes = Counter()
        self.drift = drift

    def fresh(self, base, x):
        return torch.randn_like(x)

    def step(self, base, z, emb, eps):
        self.shapes[base, len(z)] += 1
        # A controlled dependence on packing for drift checks.
        state = .95*z + .02*emb + eps
        if self.drift:
            state[..., 0] += .02 * len(z) / engine.BATCH
        return state

    def energy(self, base, z, emb):
        return (z-emb).square().sum((1, 2)) + 600.


class Reader:
    def __init__(self, weight):
        self.weight = weight
        self.widths = []

    def read(self, x, bank, k, depth):
        assert depth == 42 and bank.y.shape == (len(x), k, x.shape[-1])
        self.widths.append(k)
        score = -bank.e/100 + self.weight * bank.y.sum(-1)
        return Decision(score, score, torch.zeros_like(score), representatives(bank.y, bank.e))


@pytest.fixture
def toy(monkeypatch):
    monkeypatch.setattr(engine.adaptive, "read", Reader.read)
    bases = (Base(0), Base(5), Base(-5))
    readers = [Reader(s) for s in (-.03, .0, .1, .7)]
    x = torch.randint(0, 3, (16, 12), generator=torch.Generator().manual_seed(941))
    return bases, readers, x


def test_all_arms_against_independent_full_width_draws(toy):
    bases, readers, x = toy
    ops = Ops()
    seed = 120
    x = x.repeat(1, 75)  # 900 tokens
    batch = engine.collect(ops, bases, readers, x, seed)
    assert set(batch) == {"grids", "energy", "scores", "choices"}
    assert batch["grids"].shape == (16, 4, 8, 900) and batch["grids"].dtype == torch.uint8
    assert batch["energy"].shape == (16, 4, 8) and batch["energy"].dtype == torch.float32
    assert batch["scores"].shape == (16, 4, 4, 8) and batch["scores"].dtype == torch.float32
    assert batch["choices"].shape == (16, 4, 4) and batch["choices"].dtype == torch.uint8
    assert all(r.widths == [4, 4, 4, 4, 8] for r in readers)
    anchor, release, other = bases
    # One shared left half. Three second halves. One ordinary full-width bank.
    assert ops.shapes == {(anchor, 64): 60+24, (anchor, 32): 48, (anchor, 128): 30,
                          (release, 64): 30, (release, 32): 24,
                          (other, 64): 30, (other, 32): 24}
    full = [engine.adaptive.prefix(Ops(), b, x, seed)[1] for b in bases]
    for arm, source in enumerate((1, 2, 0, 0)):
        expected = torch.cat((full[0].y[:, :4], full[source].y[:, 4:]), 1)
        energies = torch.cat((full[0].e[:, :4], full[source].e[:, 4:]), 1)
        assert torch.equal(batch["grids"][:, arm], expected)
        assert torch.equal(batch["energy"][:, arm], energies)
        for j, reader in enumerate(readers):
            expected_score = -energies/100 + reader.weight * expected.sum(-1)
            assert torch.equal(batch["scores"][:, arm, j], expected_score)
            assert torch.equal(batch["choices"][:, arm, j], expected_score.argmax(-1))


@pytest.mark.parametrize("arm", range(4))
def test_deploy_only_evaluates_requested_sources(toy, arm):
    bases, readers, x = toy
    ops, reader = Ops(), readers[3]
    got = engine.deploy(ops, bases, reader, x, 12, arm)
    assert got.shape == x.shape
    anchor, release, other = bases
    if arm == 3:
        assert ops.shapes == {(anchor, 128): 30, (anchor, 64): 24}
        assert reader.widths == [8]
    else:
        expected = Counter()
        for b in (anchor, (release, other, anchor)[arm]):
            expected[b, 64] += 30
            expected[b, 32] += 24
        assert ops.shapes == expected
        assert reader.widths == [4, 4]


def test_local_duplicate_masks_and_earliest_ties():
    # A duplicate in the other half cannot disqualify an eligible answer.
    # Within either half, choose minimum energy, then first on equal energies.
    grids = torch.tensor([1, 1, 2, 2, 1, 1, 3, 3]).reshape(1, 8, 1)
    energy = torch.tensor([[5., 4., 1., 1., 3., 1., 9., 7.]])
    score = torch.tensor([[9., 6., 6., 7., 8., 6., 9., 4.]])
    def part(sl):
        s = score[:, sl]
        return Decision(s, s, s, representatives(grids[:, sl], energy[:, sl]))
    left, right = part(slice(4)), part(slice(4, 8))
    assert left.keep.tolist() == [[False, True, True, False]]
    assert right.keep.tolist() == [[False, True, False, True]]
    raw, choice = engine._rank(left, right)
    assert torch.equal(raw, score)
    assert choice.item() == 1
    assert part(slice(8)).choose().item() == 2


@pytest.mark.parametrize("drift", (False, True))
def test_preflight_separates_packing_drift_from_canonical_draws(toy, drift):
    audit = engine.preflight(Ops(drift), *toy, 187)
    assert audit["draw"] == 187 and audit["canonical"] and audit["joint"]
    assert audit["standalone"] == 16 and audit["noise_calls"] == 54
    assert audit["initial_lanes"] == [[0, 1, 4, 5], [2, 3, 6, 7]]
    for key in ("changed_grids", "changed_choices", "changed_answers",
                "max_energy_delta", "max_score_delta"):
        assert (audit[key] > 0) == drift


@pytest.mark.parametrize("bad_step", (0, 1, 30, 31, 54))
def test_preflight_detects_reused_lanes_even_at_last_step(toy, monkeypatch, bad_step):
    partition = engine._partition
    calls = 0

    def broken(t, groups):
        nonlocal calls
        left, right = partition(t, groups)
        calls += 1
        return left, left if calls == bad_step+1 else right

    monkeypatch.setattr(engine, "_partition", broken)
    with pytest.raises(ValueError, match="canonical lane"):
        engine.preflight(Ops(), *toy, 180)


def test_invalid_arms_or_partial_batch(toy):
    bases, readers, x = toy
    with pytest.raises(ValueError, match="unknown deployment"):
        engine.deploy(Ops(), bases, readers[0], x, 41, -1)
    with pytest.raises(ValueError, match="four private"):
        engine.collect(Ops(), bases, readers[:3], x, 41)
    with pytest.raises(ValueError, match="complete batches"):
        engine.collect(Ops(), bases, readers, x[:-1], 41)
