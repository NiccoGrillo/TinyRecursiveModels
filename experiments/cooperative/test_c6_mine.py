"""CPU checks for C6 mining. Synthetic statuses and histories only."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from . import c6_mine as m


def fake_bank(base, tokens, seed, k):
    assert not torch.is_grad_enabled()
    assert tokens.dtype == torch.long and len(tokens) == m.BATCH
    assert (base.n, k) in {(4, 4), (3, 3)}
    base.calls.append((seed, tokens[:, 0].tolist()))
    mask = torch.tensor([int(i) in base.success for i in tokens[:, 0]])
    grid = tokens[:, None].expand(-1, k, -1).byte().clone()
    grid[mask, 0, -1] = 5
    p = torch.zeros((m.BATCH, k, m.LENGTH, 3, 6), dtype=torch.float16)
    p[..., 0] = tokens[:, 0].reshape(-1, 1, 1, 1)
    return dict(p=p, grid=grid, energy=torch.ones(m.BATCH, k))


def strict(x, y, prediction):
    assert x.dtype == y.dtype == torch.long
    assert prediction.dtype == torch.uint8 and prediction.shape[2:] == x.shape
    return (prediction == y).all(-1)


def model(lanes, success):
    return SimpleNamespace(n=lanes, success=set(success), calls=[])


def example(n):
    xy = torch.full((n, 2, m.LENGTH), 2, dtype=torch.uint8)
    xy[:, :, 0] = torch.arange(n)[:, None]
    xy[:, 1, -1] = 5
    return xy


def test_controls_and_draw_schedule():
    picks = []
    draws = []
    for shard in range(m.SHARDS):
        for lo in range(0, m.ROWS, m.BLOCK):
            start = shard*m.ROWS + lo
            mask = m.control_mask(start, m.BLOCK)
            assert mask.reshape(-1, m.STRIDE).sum(1).eq(1).all()
            picks.extend((mask.nonzero().flatten()+start).tolist())
            draws.extend(m.draw(start, b, retry) for b in range(m.BLOCK//m.BATCH)
                         for retry in (True, False))
    assert len(set(picks)) == 2048
    assert len(set(draws)) == len(draws) == 65536
    for n in [1, 100, 255, 257, 1023]:
        assert m.control_mask(0, n).sum() == (n+255)//256


@pytest.mark.parametrize("kind", ["covered", "miss", "rescued"])
def test_subset_padding_keys_and_replay(kind, monkeypatch):
    monkeypatch.setattr(m, "LENGTH", 6)
    n = 53
    xy = example(n)
    start = m.ROWS
    control = int(m.control_mask(start, n).nonzero().item())
    first_fail = {3, 9, 15, 20, 33} - {control}
    if kind != "covered":
        first_fail.add(control)
    second_hit = {15} - {control}
    if kind == "rescued":
        second_hit.add(control)
    a, b = model(4, set(range(n))-first_fail), model(3, second_hit)
    out, stats = m.mine_block(xy, start, a, b, fake_bank, strict, audit=True)
    assert a.calls[0] == a.calls[1] and b.calls[0] == b.calls[1]
    assert set(b.calls[0][1]) == first_fail | {control}
    assert stats["misses"] == len(first_fail-second_hit)
    assert stats["covered"] == (kind != "miss")
    assert stats["retried"] == len(first_fail | {control})
    ids = out["ids"] - start
    assert ids.tolist() == sorted((first_fail-second_hit) | {control})
    assert torch.equal(out["x"], xy[ids, 0].long())
    assert out["p"][:, :, 0, 0, 0].eq(ids[:, None]).all()
    assert out["grid"][:, :, 0].eq(ids[:, None]).all()
    assert (~out["valid"].any(1)).sum() == stats["misses"]


def test_bad_replay(monkeypatch):
    monkeypatch.setattr(m, "LENGTH", 6)
    def unstable(base, *args):
        d = fake_bank(base, *args)
        d["energy"] *= len(base.calls)
        return d
    with pytest.raises(ValueError, match="native replay"):
        m.mine_block(example(3), 0, model(4, []), model(3, []), unstable, strict, audit=True)


def test_input_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "ROWS", 5)
    monkeypatch.setattr(m, "LENGTH", 9)
    xy = np.full((5, 2, 9), 2, np.uint8)
    xy[:, :, 0] = 3
    xy[:, :, -1] = 4
    xy[:, 1, -2] = 5
    for i in range(len(xy)):
        xy[i, :, i+1] = 1
    file = tmp_path/"train-2.bin"
    def write():
        xy.tofile(file)
        shards = [{}, {}, dict(file=file.name, sha256=m.digest(file), index=2, rows=5), {}]
        (tmp_path/"manifest.json").write_text(json.dumps(
            dict(shards=shards, rows_per_shard=5, total_rows=20)))
    write()
    assert m.inputs(tmp_path, 2)[0].tolist() == xy.tolist()
    xy[1] = xy[0]
    xy.tofile(file)
    with pytest.raises(ValueError, match="changed training"):
        m.inputs(tmp_path, 2)
    write()
    with pytest.raises(ValueError, match="duplicate"):
        m.inputs(tmp_path, 2)


def test_interrupted_resume_same_bank_and_bad_chunk(monkeypatch, tmp_path):
    monkeypatch.setattr(m, "LENGTH", 6)
    monkeypatch.setattr(m, "ROWS", 48)
    monkeypatch.setattr(m, "BLOCK", 16)
    xy = example(m.ROWS)
    monkeypatch.setattr(m, "inputs", lambda *args: (xy, "meta", "xy"))
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)

    def fake_write(folder, name, obj):
        torch.save(obj, folder/name)
        return m.digest(folder/name)

    def save_json(path, obj):
        path.write_text(json.dumps(obj))

    class Model:
        def __init__(self, lanes):
            self.n, self.calls, self.success = lanes, [], {1, 9, 23, 45}
        def eval(self):
            return self
        def cuda(self):
            return self

    def probe(*args):
        assert torch.is_grad_enabled()
        return Model(3), None

    c3 = SimpleNamespace(verify=lambda: None, SEEDS={17: ("job", "hash")},
                         load_base=lambda *a: Model(4), prime=probe, strict=strict, write=fake_write)
    monkeypatch.setitem(sys.modules, "c3train", c3)
    monkeypatch.setitem(sys.modules, "c4_train", SimpleNamespace(
        PARENTS={"private": ("job", "hash")}, frozen=probe))
    monkeypatch.setitem(sys.modules, "pg_cache", SimpleNamespace(source_bank=fake_bank))
    monkeypatch.setitem(sys.modules, "io_utils", SimpleNamespace(start=lambda *a: None, save_json=save_json))
    def run(job, prior=None):
        folder = tmp_path/job
        folder.mkdir()
        (folder/"code.txt").write_text("code")
        with torch.no_grad():
            m.mine(tmp_path, tmp_path, tmp_path, 0, folder, prior, 100)
        return folder

    clock = iter([1, 101])
    with monkeypatch.context() as patch:
        patch.setattr(m, "time", SimpleNamespace(time=lambda: next(clock, 101), monotonic=lambda: 0))
        with pytest.raises(SystemExit) as exc:
            run("1")
        assert exc.value.code == 75
    monkeypatch.setattr(m, "time", SimpleNamespace(time=lambda: 0, monotonic=lambda: 0))
    assert json.loads((tmp_path/"1/progress.json").read_text())["rows"] == 16
    resumed = run("2", tmp_path/"1")
    complete = run("3")
    a, b = (torch.load(folder/"bank.pt", weights_only=True) for folder in (resumed, complete))
    assert all(torch.equal(a[k], b[k]) for k in a)
    (tmp_path/"1/chunks/block-0.pt").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="changed prior block"):
        run("4", tmp_path/"1")
