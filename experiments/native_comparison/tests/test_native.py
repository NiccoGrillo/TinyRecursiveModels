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
from experiments.native_comparison import confidence, native, stage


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
    out = tmp_path/"native2"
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
        assert set(native.PACKAGE) == paths.keys()-ref["code"].keys()
        for name in paths.keys()-set(native.PACKAGE):
            assert ref["code"][name] == manifest[name]


@torch.no_grad()
def test_observation_leaves_every_grid_reader_and_rng_state_unchanged():
    ops, x, readers = toy()
    x[:, 0] = 2
    expected = native.collect(ops, ops, readers, x, 15100053)
    state = torch.random.get_rng_state()
    ops.shapes.clear()
    got, added = native.observed(ops, ops, readers, x, 15100053)
    assert torch.equal(state, torch.random.get_rng_state())
    assert ops.shapes == ([128]*30+[64]*24)*4
    assert all(torch.equal(value, got[name]) for name, value in expected.items())
    assert added["ranks"].shape == added["pooled"].shape == (16, 7, 24)
    assert added["choice"].shape == (16, 4, 7)
    assert torch.equal(added["ranks"][:, :4], added["pooled"][:, :4])
    assert added["ranks"].dtype == added["pooled"].dtype == torch.float64
    assert added["choice"].dtype == torch.uint8


def test_single_clock_confidence_matches_fprm_controls_and_avoids_future_reads():
    from experiments.family_transfer import controls
    torch.manual_seed(407)
    x = torch.randint(1, 5, (2, 900))
    logits = torch.randn(2, 24, 900, 6).bfloat16()
    logits[:, 3:6] = logits[:, 2:3]
    grids = logits.argmax(-1).byte()
    zeros = torch.zeros(2, 8)
    def reference(z, dim):
        return controls.stablemax(z).log()
    observed = confidence.summarize(x, grids, logits, check_native=reference)
    names = [name for name in confidence.CONTROLS if name != "entropy"]
    a = [confidence.CONTROLS.index(k) for k in names]
    b = [controls.CONTROLS.index(k) for k in names]
    for j in range(3):
        cols = slice(j*8, (j+1)*8)
        bank, rivals = controls.statistics(x, logits[:, cols], zeros, zeros)
        assert torch.equal(grids[:, cols], bank)
        torch.testing.assert_close(observed["ranks"][:, a, cols], rivals[:, b], rtol=1e-14, atol=1e-14)
        assert torch.equal(observed["choice"][:, j, a].long(), controls.control_choices(rivals)[:, b]+j*8)
    y = logits.clone()
    y[:, 8:] = 0
    other = confidence.summarize(x, y.argmax(-1).byte(), y)
    assert torch.equal(other["ranks"][:, :, :8], observed["ranks"][:, :, :8])
    assert torch.equal(other["choice"][:, 0], observed["choice"][:, 0])
    assert not torch.equal(other["pooled"][:, 4:], observed["pooled"][:, 4:])
    with pytest.raises(ValueError, match="order"):
        confidence.summarize(x, grids.roll(1, 1), logits)


def test_entropy_and_archive_vote_ties_use_mean_then_earliest():
    x = torch.tensor([[2, 1, 3]])
    logits = torch.zeros(1, 24, 3, 6)
    # Non-space positions must be ignored for probability scores.
    logits[0, :12, 0, 3] = 1
    logits[0, 12:, 0, 1] = 3
    logits[0, 23, 1:, 0] = 1000
    pred = logits.argmax(-1).byte()
    got = confidence.summarize(x, pred, logits)
    p = torch.tensor([1, 4, 1, 1, 1, 1], dtype=torch.float64)/9
    assert got["pooled"][0, 3, 23].item() == pytest.approx((p*p.log()).sum().item())
    assert got["pooled"][0, 4].tolist() == [12]*24
    assert got["pooled"][0, 5].tolist() == [-12]*24
    assert got["pooled"][0, 6, 12].item() == pytest.approx(np.log((4/9+1/7)/2))
    assert got["choice"][0].tolist() == [[0]*7, [12, 12, 12, 12, 12, 12, 12], [16]*7, [12]*7]
    with pytest.raises(ValueError, match="original spaces"):
        confidence.summarize(torch.ones_like(x), pred, logits)


def test_supplement_hashes_new_choices_separately_and_binds_original_receipt(tmp_path):
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    def save(path, data):
        path.write_text(json.dumps(data))
    original = dict(job="12345", seed=17, root=15100017, clocks=[42, 84, 168], table=native.TEST,
                    grids_sha="a"*64, selections_sha="b"*64, code={}, n=16, batch=16)
    dummy = dict(pooled=np.zeros((16, 7, 24)), ranks=np.zeros((16, 7, 24)),
                 choice=np.zeros((16, 4, 7), np.uint8))
    digest = native.supplement(tmp_path, original, dummy, sha, save)
    assert digest == sha(tmp_path/"confidence.json")
    receipt = json.loads((tmp_path/"confidence.json").read_text())
    assert receipt == dict(original, controls=list(confidence.CONTROLS),
                           confidence_sha=sha(tmp_path/"confidence.npz"))
    with np.load(tmp_path/"confidence.npz", allow_pickle=False) as bank:
        assert set(bank) == set(dummy)
        for key in dummy:
            np.testing.assert_array_equal(dummy[key], bank[key])
