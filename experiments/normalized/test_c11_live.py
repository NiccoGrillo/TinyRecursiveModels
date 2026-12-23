"""Synthetic C11 evaluation only. No trained weights, datasets or label access."""
from copy import deepcopy

import numpy as np
import pytest
import torch

from . import c11_live as live, c11_model, c11_stats
from .test_mix_eval import example


B = live.BATCH
index = live.NAMES.index


class Toy:
    training = False

    def __init__(self, shift):
        self.shift = shift
        self.lm_head = torch.nn.Linear(6, 6, bias=False)

    def decode(self, z):
        return z

    def input_embeddings(self, tokens):
        return torch.nn.functional.one_hot(tokens.long(), 6).bfloat16()


class Ops:
    def __init__(self, trace=False):
        self.trace = trace
        self.calls = []
        self.evals = []

    @staticmethod
    def fresh(model, x):
        return torch.randn_like(x)

    def step(self, model, z, x, eps):
        if self.trace:
            self.calls.append((x, eps))
        return (.9*z.float() + eps.float() + .2*x.float().roll(model.shift, -1)).to(z.dtype)

    def energy(self, model, z, x):
        if self.trace:
            self.evals.append(x)
        return 600 - (z.float() + x.float()).sum((1, 2))


def settings(n):
    x, selector = example(n)
    originals = {k: Toy(i) for i, k in enumerate(live.SEEDS)}
    models = {k: c11_model.Generator(k, shape=(3, 4), width=8).eval() for k in live.ARMS}
    return originals, models, selector.reader, x


def test_packed_field_clocks_and_terminal_energy():
    bases, _, _, x = settings(B)
    base = bases[17]
    template = base.input_embeddings(x)
    stream = live.draw(17, 1, 3)
    ref, modified = Ops(True), Ops(True)
    _, original = live.mix_roll.prefix(ref, base, x, stream, 1)
    rng = torch.get_rng_state()
    delta = (torch.arange(4)[None, :, None, None] + torch.arange(B)[:, None, None, None]/16. + 1)
    delta = delta.expand(-1, -1, x.size(1), template.size(-1))
    result, _ = live.run(modified, base, x, stream, delta)
    assert torch.equal(torch.get_rng_state(), rng)
    assert len(modified.calls) == len(ref.calls) == 54
    assert sum(len(a) for a, _ in modified.calls) == 4*42*B
    assert all(torch.equal(a[1], b[1]) for a, b in zip(modified.calls, ref.calls))
    assert all(torch.equal(v, template.repeat(2, 1, 1)) for v in modified.evals)
    expected = (template[:, None].float() + delta).bfloat16()
    seen = [a for a, _ in modified.calls]
    sequence = seen[:30] + [torch.cat(seen[i:i+2]) for i in range(30, 54, 2)]
    for t, value in enumerate(sequence, 1):
        lanes = value.reshape(4, B, *value.shape[1:])[[0, 2, 1, 3]].transpose(0, 1)
        assert torch.equal(lanes, expected if t <= 39 else template[:, None].expand_as(lanes))
    assert not torch.equal(result.e, original.e)
    zero, _ = live.run(Ops(), base, x, stream, torch.zeros_like(delta))
    assert torch.equal(zero.y, original.y) and torch.equal(zero.e, original.e)


@pytest.fixture(scope="module")
def panels():
    setup = settings(B+3)
    log = []
    panels = [live.deploy(Ops(), *setup, 53, r, log.append) for r in range(3)]
    assert log == [1, 2]*3
    return setup, panels


def test_live_controls_and_swap_provenance(panels):
    (originals, models, _, x), records = panels
    assert live.NAMES == c11_stats.NAMES and live.READERS == c11_stats.READERS
    live.verify_swaps([t for _, t in records])
    for r, (data, t) in enumerate(records):
        live.validate(data, 53, r, *x.shape)
        assert t["donors"] == [107, 17] and t["padded"] == B-3
        assert t["executed_per_live_policy"] == 2*B*336
        assert set(t["live"]) == set(live.NAMES) - {"swap", "half"}
        assert all(v["layouts"] == len(x) for v in t["live"].values())
        assert set(t["fields"]) == {*live.ARMS, "repeat", "swap", "uniform"}
        assert all(0 < v["rms"] <= c11_model.CAP and v["applied_rms"] > 0
                   and v["between_slots_rms"] > 0 for v in t["fields"].values())
        g = data["grids"]
        assert np.array_equal(data["swap_donors"], records[(r+1)%3][0]["grids"][:, 0, :4])
        assert t["swap"]["grid_slots_changed"] == int(
            (g[:, index("peer_team"), 4:] != g[:, index("swap"), 4:]).any(-1).sum())
        assert t["swap"]["field_slots_changed"] > 0
        assert t["swap"]["applied_difference_rms"] > 0
        assert np.array_equal(g[:, index("half"), :6], g[:, index("original"), :6])
        assert np.array_equal(g[:, index("half"), 6:], g[:, index("peer_team"), 6:])

    data = records[2][0]
    assert data["draws"].tolist() == [291300000, 291300100]
    # Directly rerun the first batch. Use the actual protected grids from
    # repeat zero as independent conditioning for the wraparound swap.
    stream = live.draw(53, 2, 0)
    for k, seed in (("original", 53), ("next", 107), ("previous", 17)):
        _, expected = live.mix_roll.prefix(Ops(), originals[seed], x[:B], stream, 1)
        assert np.array_equal(data["grids"][:B, index(k), 4:], expected.y.numpy())
    for k in ("peer_team", "swap", "repeat", "uniform"):
        donor = records[0 if k=="swap" else 2][0]["grids"][:B, 0, :4]
        delta = c11_model.field(models["peer_team"], x[:B], torch.from_numpy(donor),
                                c11_model.basis(originals[53]), repeat=k=="repeat", uniform=k=="uniform")
        expected, _ = live.run(Ops(), originals[53], x[:B], stream, delta)
        assert np.array_equal(data["energy"][:B, index(k), 4:], expected.e.numpy())
        assert np.array_equal(data["grids"][:B, index(k), 4:], expected.y.numpy())


@pytest.mark.parametrize("key,idx,msg", [
    ("grids", (0, index("swap"), 0, 1), "first four"),
    ("grids", (0, index("half"), 4, 1), "half panel"),
    ("energy", (2, index("half"), 7), "half panel"),
    ("choices", (1, 1, 3), "choices"),
    ("choices", (2, 2, 0), "choices"),
    ("keep", (2, 3, 1), "duplicate"),
    ("constant_keep", (4, 2, 6), "duplicate"),
    ("draws", (1,), "arrays"),
])
def test_bad_arrays(panels, key, idx, msg):
    (_, _, _, x), records = panels
    data = records[0][0]
    v = data[key].copy()
    if v.dtype == np.bool_:
        v[idx] = not v[idx]
    elif key == "grids":
        v[idx] = (int(v[idx])+1)%6
    else:
        v[idx] += 1
    with pytest.raises(ValueError, match=msg):
        live.validate({**data, key: v}, 53, 0, *x.shape)


def test_wrong_draw_and_mislabeled_swap(panels):
    (_, _, _, x), records = panels
    timings = deepcopy([t for _, t in records])
    timings[0]["swap"]["swap_donors_sha256"] = "0"*64
    with pytest.raises(ValueError, match="provenance"):
        live.verify_swaps(timings)
    data = records[0][0]
    with pytest.raises(ValueError, match="identical evidence"):
        live.validate({**data, "swap_donors": data["grids"][:, 0, :4]}, 53, 0, *x.shape)
    with pytest.raises(ValueError, match="arrays"):
        live.validate(data, 53, 1, *x.shape)
    with pytest.raises(ValueError, match="stream"):
        live.draw(17, 3, 0)
