"""Synthetic receipt, indexing and control-flow tests. No solver or reader weights."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ..answer_revision.test_revision_eval import load as frozen_stub
from . import deploy_stage, report


def evaluator(monkeypatch):
    spec = importlib.util.spec_from_file_location("_budget_eval", Path(__file__).with_name("evaluate.py"))
    module = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "revision_eval", frozen_stub(monkeypatch))
        spec.loader.exec_module(module)
    return module


def test_disjoint_proposals(monkeypatch):
    m = evaluator(monkeypatch)
    assert m.METHODS == report.METHODS
    slots = m.indices()
    assert slots.shape == (9,12) and np.all(slots[:, :8] == np.arange(8))
    assert np.array_equal(slots[:4, 8:].flatten(), np.arange(12,28))
    for width, ids in enumerate(slots[4:], 8):
        assert np.array_equal(ids[:width], np.arange(width))
        assert not ids[width:].any()


def test_shared_and_standalone(monkeypatch):
    m = evaluator(monkeypatch)
    # Construct synthetic observations and deterministic scores. Standalone
    # comparisons pass through the previously frozen deployment wrapper.
    x = torch.zeros((16, 5), dtype=torch.long)
    grid = torch.zeros((16, 8, 5), dtype=torch.uint8)
    grid[:, :, 0] = torch.arange(8)
    history = torch.zeros((16, 4, 5, 3, 6), dtype=torch.float16)
    def trajectories(solver, tokens, draw, width, collect, native=False):
        assert width == 8
        return grid, history if collect else None
    def drafts(models, reader, tokens, initial, p, order, arm):
        assert tuple(models) == (arm,) and p is history and initial is grid
        return torch.full_like(grid[:, :4], models[arm])
    def rank(reader, tokens, panel):
        values = panel[:, :, 0].float()
        return values.argmax(1), values
    m.base.source_bank = lambda *a, **k: dict(grid=grid, p=history)
    m.base.trajectories = trajectories
    m.base.extra_four = lambda *a: torch.full_like(grid[:, :4], 20)
    m.base.drafts = drafts
    m.base.rank = rank
    nets = {key: i+8 for i, key in enumerate(m.DRAFTS)}
    g, p = m.shared(None, None, nets, x, 712, parity=True)
    assert g.shape == (16,28,5)
    assert p["choice"][0].tolist() == [8,8,8,8,7,8,8,8,8]
    assert p["scores"][0,:4,8].tolist() == [8.,9.,10.,11.]
    assert p["draw"].dtype == torch.int64 and (p["draw"] == 712).all()
    assert p["edits"].shape == (16,4,4)
    p["choice"][2, 1] = 3
    with pytest.raises(ValueError, match="standalone/shared"):
        m.parity_check(None, None, nets, x, 712, g, history, p)


def test_seals_and_cpu_validation(monkeypatch,tmp_path):
    m = evaluator(monkeypatch)
    m.N = m.base.N = 16
    monkeypatch.setattr(report, "N", m.N)
    path = tmp_path/"test.csv"
    path.write_text("question,answer\n" + ("#"*900+","+"#"*900+"\n")*m.N)
    sha = m.digest(path)
    questions = m.base.column(path, "question")
    grids = np.ones((m.N, m.SLOTS, 900), dtype=np.uint8)
    grids[:, [8,12,16,20,24], 0] = 3  # identical across disjoint panels
    attrs = np.zeros((m.N, 4, 4), dtype=np.int16)
    attrs[..., 0] = 1
    d = dict(order=np.tile(np.arange(4,dtype=np.uint8), (m.N,1)),
             scores=np.zeros((m.N,9,12), dtype=np.float32),
             choice=np.zeros((m.N,9), dtype=np.uint8),
             draw=np.full(m.N, 148000000, dtype=np.int64),
             edits=attrs, absent=attrs, borrowed=np.zeros_like(attrs))
    seals = m.archive(tmp_path, grids, d)
    scorer = SimpleNamespace(EMPTY=2, PATH=5, score_maze=lambda *a: dict(shortest_path=True))
    digest = m.score_sealed(tmp_path, seals, path, sha, questions, scorer)
    assert digest == m.digest(tmp_path/"groups.npz")
    with np.load(tmp_path/"groups.npz", allow_pickle=False) as g:
        assert (g["first"][:,:4,8] == 8).all() and (g["first"][:,4,8:] == 0).all()
        assert g["strict"][:,:,0].all() and not g["strict"][:,:4,8].any()
        report.validate({**dict(g),**d}, 17)
    m.base.column = lambda *_: pytest.fail("unsealed label access")
    with pytest.raises(ValueError, match="changed test table"):
        m.score_sealed(tmp_path, seals, path, sha[::-1], questions, scorer)
    (tmp_path/"decisions.npz").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="changed decisions"):
        m.score_sealed(tmp_path, seals, path, sha, questions, scorer)


def test_reject_bad_training_prefix(monkeypatch,tmp_path):
    m = evaluator(monkeypatch)
    seed, arm, job = 17, "paired", "1700001"
    m.base.CACHES = {}
    identity = dict(seed=seed, code={}, cache={}, reader=m.base.READERS[seed])
    cfg = dict(identity=identity, arm=arm, steps=16000, audit=job, seed=seed)
    path = tmp_path/"ema_16000.pt"
    path.write_bytes(b"receipt-only")
    meta = dict(config=cfg, arm=arm, steps=16000, seed=seed, prefix_sha="a"*64,
                schedule_sha="b"*64, ema_sha=m.digest(path))
    expected = dict(old={"17":{"paired":{"schedule":"a"*64}}}, code={"16000":{}})
    (tmp_path/"config.json").write_text(json.dumps(cfg))
    (tmp_path/"done.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="different first 8000 draws"):
        m.fit_receipt(tmp_path, seed, arm, 16000, "1700002", expected)
    meta.update(unique=100)
    (tmp_path/"done.json").write_text(json.dumps(meta))
    record, cfg2, unique, _ = m.fit_receipt(tmp_path, seed, arm, 16000, job, expected)
    assert record["prefix"] == "a"*64 and unique == 100 and cfg2 == cfg
    meta.update(prefix_sha="c"*64)
    (tmp_path/"done.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="different first 8000 draws"):
        m.fit_receipt(tmp_path, seed, arm, 16000, job, expected)
    with pytest.raises(ValueError, match="wrong original fit"):
        m.fit_receipt(tmp_path, seed, arm, 8000, job, expected)


def test_flat_stage(monkeypatch,tmp_path):
    m = evaluator(monkeypatch)
    m.HERE = tmp_path/"fresh"
    deploy_stage.stage(m.HERE)
    digest = m.code()
    assert digest == deploy_stage.evaluation_code()
    assert digest["report.py"] == deploy_stage.digest(Path(report.__file__))
    for file in ("evaluate.slurm", "evaluate.sh"):
        subprocess.run(["bash","-n", str(m.HERE/file)],check=True)
    expected = json.loads((m.HERE/"expected.json").read_text())
    for seed, pair in m.OLD.items():
        for arm, job in zip(m.ARMS, pair, strict=True):
            old = expected["old"][str(seed)][arm]
            assert old["job"] == job
            assert old["schedule"] == old["prefix"]
    assert all(digest[k] == v for k,v in expected["code"]["8000"].items())
    (m.HERE/"evaluate.py").write_text("wrong")
    with pytest.raises(ValueError, match="source drift"):
        m.code()
    with pytest.raises(FileExistsError):
        deploy_stage.stage(m.HERE)
