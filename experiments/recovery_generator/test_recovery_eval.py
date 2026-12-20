"""Verify same-noise controls and receipts on an analytic synthetic solver."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.paired_generation import pg_model
from experiments.paired_generation.test_pg_report import evaluation
from experiments.recovery_generator import prior, recovery_report as report
from experiments.recovery_generator.test_recovery import fixture


def setup_eval(monkeypatch):
    sim, base, reader, net, bank = fixture(monkeypatch)
    m = evaluation(monkeypatch)
    for name in ("embeddings", "fresh", "energy", "step", "log_stablemax"):
        setattr(m, name, getattr(sim, name))
    def src(*a):
        return {k:v for k,v in m.first_wave(*a).items() if k != "z"}
    spec = importlib.util.spec_from_file_location(
        "_recovery_eval", Path(__file__).with_name("recovery_eval.py"))
    runner = importlib.util.module_from_spec(spec)
    stub = SimpleNamespace
    with monkeypatch.context() as patch:
        modules = dict(backbone=m, feedback=sim, io_utils=stub(
            digest=lambda p: hashlib.sha256(p.read_bytes()).hexdigest(),
            sources=None, save_json=None, start=None, table=None), metrics=m,
            pg_cache=stub(embeddings=sim.embeddings, key=None, RANGES={}, signature=None,
                          source_bank=src), pg_eval=m, pg_model=pg_model,
            pg_rollout=stub(READERS={17: "abc"}), prior=prior, recovery=sim)
        for key,val in modules.items():
            patch.setitem(sys.modules, key, val)
        spec.loader.exec_module(runner)
    nets = {k:copy.deepcopy(net).eval() for k in prior.ARMS}
    with torch.no_grad():
        for i,k in enumerate(prior.ARMS):
            nets[k].router[-1].bias[(i+1)%3] += 5
    return runner, base, reader, nets, bank


def test_paired_noise_and_reconstruct_public_receipts(monkeypatch, tmp_path):
    m, base, reader, nets, b = setup_eval(monkeypatch)
    assert m.METHODS == report.METHODS and m.TIMED == report.TIMED
    assert m.CLI == ("paired", "single", "private") and m.EXPECTED == report.TEST
    x = b["x"]
    out = m.panels(base, reader, nets, x, 491, True)
    grid = out.pop("grids")
    assert grid.shape == (len(x),14,8,36)
    assert (out["support"][:,1] > 0).any() and not out["support"][:,2].any()
    assert (out["action"][:,-1] == 2).all() and (out["action"][:,2] == 0).all()
    hit = (grid == grid[:,:1,4:5]).all(-1)
    first = (grid[:,:,:,None] == grid[:,:,None,:]).all(-1).argmax(-1)
    np.savez(tmp_path/"decisions.npz", **out)
    np.savez(tmp_path/"groups.npz", **out, first=first, layout=np.arange(len(x)),
             strict=hit, exact=hit, shortest=hit)
    checked = report.checked_arrays(tmp_path, len(x))
    assert checked["available"][:,0].all()
    with torch.no_grad():
        nets["private"].router[-1].bias[0] += 10
    off = m.panels(base, reader, nets, x, 491, False)
    np.testing.assert_array_equal(off["grids"][:,-2], off["grids"][:,-1])
    np.testing.assert_array_equal(off["energy"][:,-2], off["energy"][:,-1])


def test_dev_noise_ceilings_only(monkeypatch):
    m, base, reader, nets, b = setup_eval(monkeypatch)
    batch = m.development_batch(base, reader, nets, b["x"], b["y"], 1030, 2050, 3610)
    assert set(batch) == set((*prior.ARMS, *m.NOISE))
    for name, row in batch.items():
        c = m.totals(row)
        report.events(c,len(b["x"]))
        if name in m.NOISE:
            assert c["identity"] == 4*len(b["x"])
            assert c["base_available"] == c["available"]
            assert c["base_selected"] == c["selected"]


def test_frozen_sources_and_shared_fit_order(monkeypatch, tmp_path):
    m, base, reader, nets, _ = setup_eval(monkeypatch)
    m.build = lambda data, seed:(base, reader, nets["paired"])
    m.sources = lambda: {**{k:k for k in m.EXTRA}, "run.slurm":"training"}
    m.signature = lambda seed: {"seed":seed}
    jobs = ["311", "312", "313"]
    for job, arm in zip(jobs, m.CLI, strict=True):
        folder = tmp_path/job
        folder.mkdir()
        ident = dict(cache_sha="train", reader="abc", source=m.signature(17),
                     code={"run.slurm":"training"})
        cfg = dict(seed=17, arm=arm, steps=6000, identity=ident)
        common = dict(config=cfg, arm=arm, seed=17, schedule_sha="123")
        path = folder/"ema_6000.pt"
        torch.save(dict(**common, step=6000, ema=nets[arm].state_dict()), path)
        done = dict(**common, steps=6000, unique=22, ema_sha=m.digest(path))
        (folder/"config.json").write_text(json.dumps(cfg))
        (folder/"done.json").write_text(json.dumps(done))
    args = (tmp_path, tmp_path/"314", 17)
    _,_,actual,info = m.restore(*args, jobs)
    assert set(actual) == set(nets)
    assert [info[arm]["job"] for arm in m.CLI] == jobs
    for name in actual:
        assert not actual[name].training
        assert torch.equal(actual[name].router[-1].bias, nets[name].router[-1].bias)
    with pytest.raises(ValueError, match="inconsistent"):
        m.restore(*args, jobs[::-1])
    with pytest.raises(ValueError, match="separate"):
        m.restore(*args, jobs[:1]*3)
    done["schedule_sha"] = "different"
    (folder/"done.json").write_text(json.dumps(done))
    with pytest.raises(ValueError, match="unmatched"):
        m.restore(*args, jobs)


def test_eval_seals_predictions_before_reading_test_labels(monkeypatch, tmp_path):
    """Run the last shard through filesystem handoff with only synthetic data."""
    m, base, reader, nets, b = setup_eval(monkeypatch)
    m.start = lambda *args: None
    m.verify = lambda: None
    m.restore = lambda *args: (base, reader, nets, {})
    m.code = lambda: {}
    m.save_json = lambda path,data: path.write_text(json.dumps(data))
    m.HALF = m.BATCH = len(b["x"])
    m.HERE = tmp_path
    m.EXPECTED = m.digest(Path(__file__))
    (tmp_path/"test.csv").write_bytes(Path(__file__).read_bytes())
    manifest = dict(rows=2*m.HALF, sha256=m.EXPECTED)
    (tmp_path/"fresh.json").write_text(json.dumps(dict(test=manifest)))
    run = tmp_path/"315"
    run.mkdir()
    tensor = torch.as_tensor
    monkeypatch.setattr(torch, "as_tensor", lambda a,**kw: tensor(a, **{
        k:("cpu" if k == "device" else v) for k,v in kw.items()}))
    monkeypatch.setitem(sys.modules, "evaluators", SimpleNamespace(maze_path=None))
    events = []
    def column(path,offset,name):
        assert path == tmp_path/"test.csv" and offset == m.HALF
        if name == "answer":
            assert (run/"decisions.npz").is_file() and (run/"private.npz").is_file()
            assert not (run/"groups.npz").exists()
        events.append(name)
        return b["x" if name == "question" else "y"].numpy()
    def score(grids,x,y,_):
        assert events == ["question","answer"]
        events.append("score")
        flags = (grids == y[None,:,None]).all(-1)
        first = (grids[:,:,:,None] == grids[:,:,None,:]).all(-1).argmax(-1)
        return dict(first=first, strict=flags, exact=flags, shortest=flags)
    m.test_column, m.score = column, score
    m.evaluate(tmp_path, run, 17, "last", ("311","312","313"))
    assert events == ["question","answer","score"]
    meta = m.read(run/"evaluation.json")
    assert meta["timing"] is None and meta["diagnostic"] is None
    assert meta["source"] == manifest and meta["groups_sha"] == m.digest(run/"groups.npz")
    report.checked_arrays(run, m.HALF, m.HALF)
