"""Numerical and work-accounting tests on tiny CPU dynamics only."""
import pytest
import torch

from . import width_roll as w
from .test_mix_eval import Ops


def fixture():
    x = torch.arange(w.a.BATCH*5).reshape(w.a.BATCH, 5).int() % 6
    return Ops(0), (Ops(0), Ops(1), Ops(2)), x, 5400


def equal(left, right):
    assert torch.equal(left.y, right.y)
    assert torch.equal(left.e, right.e)


def part(panel, columns):
    return w.a.Bank(panel.e[:, columns], panel.y[:, columns])


@pytest.mark.parametrize("depth", w.CLOCKS)
def test_mixed_work_and_endpoint(depth):
    ops, models, x, draw = fixture()
    blocks = (0, 1, 2, 0)
    full = w.bank(ops, models, x, draw, depth, blocks)
    assert full.y.shape == (len(x), len(blocks)*4*(1+w.CLOCKS.index(depth)), x.size(1))
    assert full.y.dtype == torch.uint8 and full.e.dtype == torch.float32
    assert [m.work for m in models] == [len(x)*depth*k for k in (8, 4, 4)]
    end = w.bank(ops, models, x, draw, depth, blocks, history=False)
    equal(end, part(full, slice(-16, None)))
    assert [m.work for m in models] == [len(x)*2*depth*k for k in (8, 4, 4)]


def test_nested_detached_groups_and_slots():
    ops, models, x, draw = fixture()
    dense = w.bank(ops, models, x, draw, 168, (0,)*8)
    assert dense.y.shape == (16, 128, 5)
    assert models[0].work == len(x)*32*168
    # Compare the separate calls that produce the non-rectangular sealed bank.
    for offset, width, depth in ((0, 8, 168), (8, 8, 84), (16, 16, 42)):
        partial = w.bank(ops, models, x, draw+10*(offset//8), depth, (0,)*(width//4))
        columns = [j*32+i for j,t in enumerate(w.CLOCKS) if t <= depth
                   for i in range(offset, offset+width)]
        equal(partial, part(dense, columns))
    # A donor in a different slot must follow that slot's own independent draw.
    mixed = w.bank(ops, models, x, draw, 42, (0, 1, 2), history=False)
    equal(part(mixed, slice(0, 4)), part(dense, slice(32, 36)))
    for i, index in ((1, 1), (2, 2)):
        _, expected = w.mix_roll.prefix(ops, models[index], x, draw+10*(i//2), i%2)
        equal(part(mixed, slice(4*i, 4*i+4)), expected)
    assert not torch.equal(part(dense, slice(0, 8)).e, part(dense, slice(8, 16)).e)


@pytest.mark.parametrize("width", (8, 16))
def test_packed_matches_native_shallow_and_full(width):
    ops, models, x, draw = fixture()
    blocks = (1,) * (width//4)
    packed = w.bank(ops, models, x, draw, 168, blocks, packed=True)
    shallow = w.bank(ops, models, x, draw, 21, blocks, history=False, packed=True)
    assert models[1].work == len(x)*width*(168+21)
    equal(part(packed, slice(0, width)), shallow)
    state, early = w.a.prefix(ops, models[1], x, draw, width)
    equal(part(packed, slice(width, None)), w.a.finish(ops, models[1], state, early))
    canonical = w.bank(ops, models, x, draw, 168, blocks)
    equal(packed, canonical)


def test_probe_checks_replay_and_rejects_bad_noise(monkeypatch):
    args = fixture()
    evidence = w.probe(*args)
    assert evidence["matched_initial"] and evidence["matched_noise"]
    assert evidence["mix1_replay"] and evidence["canonical_endpoint_replay"]
    assert evidence["packed_native_replay"]
    assert all(v["grids_changed"] == v["energies_changed"] == 0
               for v in evidence["packing"].values())
    original = w.mix_roll.noise

    def corrupt(z, groups, half):
        return original(z, groups, 1-half)
    monkeypatch.setattr(w.mix_roll, "noise", corrupt)
    with pytest.raises(ValueError, match="innovations"):
        w.probe(*args)


@pytest.mark.parametrize(("depth","blocks","packed"), [
    (21, (), False), (42, (0,)*9, False), (42, (3,), False), (42, (-1,), False),
    (126, (0, 0), False), (84, (0, 1), True), (21, (0,)*8, True), (42, (0,), True),
])
def test_bad_plan(depth, blocks, packed):
    with pytest.raises(ValueError):
        w.bank(*fixture(), depth, blocks, packed=packed)
