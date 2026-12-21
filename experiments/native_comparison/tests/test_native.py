"""No weights, evaluation rows, CUDA or Slurm. Test the replay on synthetic CPU traces."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch

from experiments.live_budget.test_adaptive import toy
from experiments.marginal_value.rollout import collect as original
from experiments.marginal_value.test_priority import params
from experiments.native_comparison import native, stage


def test_energy_selection_uses_global_slots_and_first_ties():
    energy = torch.full((3, 24), 42.0)
    energy[0, [3, 6, 9, 20]] = 10
    energy[1, [1, 8, 23]] = torch.tensor([3., 2., 1.])
    energy[2, [10, 11, 17]] = torch.tensor([0., 0., 2.])
    chosen = native.native_choices(energy)
    assert chosen.dtype == torch.uint8
    assert chosen.tolist() == [[0, 8, 16, 3, 9, 20, 3], [0, 8, 16, 1, 8, 23, 23],
                               [0, 8, 16, 0, 10, 17, 10]]
    with pytest.raises(ValueError):
        native.native_choices(energy[:, :16])


@torch.no_grad()
@pytest.mark.parametrize("stream", [15100017, 15100053])
def test_previously_deployed_draw_with_live_compact_calls(stream, monkeypatch):
    ops, x, readers = toy()
    draw = stream+100*113
    ref = original(ops, ops, readers, x, draw, [params(j) for j in range(4)])
    ops.shapes.clear()
    bank = native.collect(ops, ops, readers, x, draw)
    assert ops.shapes == ([128]*30+[64]*24)*4
    ids = bank["choice"].long()
    assert torch.equal(ids, ref["choice"][:, :2].long())
    rows = torch.arange(len(x))
    assert torch.equal(bank["grids"][rows[:, None, None], ids], ref["grids"][:, :2])
    early = bank["early_score"].gather(2, ids[:, 0, :, None]).squeeze(2)
    assert torch.equal(early, ref["features"][:, :, 0])
    assert torch.equal(bank["e"][rows[:, None], ids[:, 0]], ref["features"][:, :, 2])
    assert bank["full_score"].shape == (16, 4, 24)
    assert bank["early_score"].shape == (16, 4, 8)
    calls = []
    def decode(z):
        calls.append(len(z))
        return z
    monkeypatch.setattr(ops, "decode", decode)
    for name in native.TIMED:
        ops.shapes.clear()
        calls.clear()
        got = native.deploy(ops, ops, readers[1], x, draw, name)
        col = ids[:, 1, 1] if name == "full" else bank["native"][:, native.NATIVE.index(name)].long()
        assert torch.equal(got, bank["grids"][rows, col])
        assert calls == [64]*({"energy42": 2, "terminal": 2, "archive": 6, "full": 6}[name])
        assert ops.shapes == ([128]*30+[64]*24)*(1 if name == "energy42" else 4)
    with pytest.raises(ValueError):
        native.deploy(ops, ops, readers[1], x, draw, "first168")


def test_proof_rejects_changed_answers_even_if_scores_are_identical():
    n = 16
    rng = np.random.default_rng(42)
    pred = rng.integers(1, 6, size=(n, 24, 900), dtype=np.uint8)
    ids = rng.integers(8, size=(n, 6, 4), dtype=np.uint8)
    ids[:, 1] += 16
    rows = np.arange(n)[:, None, None]
    grids = pred[rows, ids]
    arr = dict(choice=ids[:, :2].copy())
    previous = dict(choice=ids.copy())
    for key in ("strict", "shortest", "exact"):
        arr[key] = rng.integers(0, 2, size=(n, 24), dtype=bool)
        previous[key] = arr[key][rows, ids]
    proof = native.match_previous(arr, pred, previous, grids, ids)
    assert proof["checked"] == n*8 and proof["matched"]
    assert proof["choice_sha"] == hashlib.sha256(ids[:, :2].tobytes()).hexdigest()
    assert proof["selected_sha"] == hashlib.sha256(grids[:, :2].tobytes()).hexdigest()
    damaged = grids.copy()
    damaged[0, 1, 2, -1] ^= 1
    with pytest.raises(ValueError, match="bytes"):
        native.match_previous(arr, pred, previous, damaged, ids)
    wrong = ids.copy()
    wrong[1, 0, 2] ^= 1
    with pytest.raises(ValueError, match="indices"):
        native.match_previous(arr, pred, previous, grids, wrong)
    previous["shortest"][1, 1, 1] ^= True
    with pytest.raises(ValueError, match="shortest"):
        native.match_previous(arr, pred, previous, grids, ids)


def test_deployment_closes_over_previous_frozen_sources(tmp_path):
    out = tmp_path/"native1"
    stage.stage(out)
    with pytest.raises(FileExistsError):
        stage.stage(out)
    paths = stage.sources()
    assert {p.name for p in out.iterdir()} == set(paths) | {"hashes.txt"}
    expected = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    manifest = {file: sha for sha, file in (row.split() for row in (out/"hashes.txt").read_text().splitlines())}
    assert expected == manifest
    for name in ("queue_native.sh", "native.slurm"):
        subprocess.run(["bash", "-n", str(out/name)], check=True)
    for name in paths:
        if name.endswith(".py"):
            compile((out/name).read_text(), name, "exec")
    # Previously published code receipts only. No inputs or past outcome arrays.
    folder = Path(native.__file__).resolve().parent.parent/"marginal_value"/"evidence"
    for seed, sha in native.RECEIPTS.items():
        path = native.prior_path(folder, seed)/"score.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        ref = json.loads(path.read_text())
        assert (ref["root"], ref["n"], ref["batch"], ref["table"]) == (
            native.STREAMS[seed], native.N, native.BATCH, native.TEST)
        for name in paths.keys()-{"native.py", "native.slurm", "README.md", "queue_native.sh"}:
            assert ref["code"][name] == manifest[name]
