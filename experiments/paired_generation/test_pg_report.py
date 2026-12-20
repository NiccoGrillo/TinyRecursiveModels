"""Synthetic controls for mixed clock tags, archive grading and uncertainty."""
import importlib.util
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.answer_archive import budget, reader
from experiments.paired_generation import pg_report as report
from experiments.paired_generation import pg_model
from experiments.paired_generation.test_pg_model import tiny_module


def evaluation(monkeypatch):
    """The actual flat adapter without loading a solver or GPU dependencies."""
    spec = importlib.util.spec_from_file_location(
        "_evaluation_fixture", Path(__file__).with_name("pg_eval.py"))
    module = importlib.util.module_from_spec(spec)
    stub = SimpleNamespace
    with monkeypatch.context() as patch:
        modules = dict(backbone=stub(ALPHABET=None, fresh=None, step=None, energy=None),
            budget=budget, feedback=stub(verify=None), metrics=stub(score=None),
            io_utils=stub(digest=None,save_json=None,start=None,table=None),
            pg_cache=stub(DEPTH=42,READS=(18,30,42),SOURCES=4,RANGES=None,
                signature=None,embeddings=None,source_bank=None),
            pg_model=stub(ARMS=("paired","single","none"),STEPS=8000),
            pg_rollout=stub(models=None,generate=None,READERS={}),reader=reader,
            **{"models.losses":stub(log_stablemax=None)})
        for key, value in modules.items():
            patch.setitem(sys.modules,key,value)
        spec.loader.exec_module(module)
    return module


def test_mixed_clocks_score_only_the_actual_time(monkeypatch):
    m = evaluation(monkeypatch)
    assert m.METHODS == report.METHODS
    torch.manual_seed(891)
    net = reader.Reader("private", shape=(5,4))
    with torch.no_grad():
        net.confidence[-1].weight.normal_()
        net.frequency.normal_()
    x = torch.randint(0,6,(2,20))
    grid = torch.randint(0,6,(2,8,20))
    grid[:,4] = grid[:,0]
    energy = torch.randn(2,8)
    short = budget.visible(net,x,grid,energy,8,42)
    full = budget.visible(net,x,grid,energy,4,84)
    assert not torch.equal(short.score, full.score)
    for k in range(5):
        test = m.mixed_reader(net,x,grid,energy,k)
        assert torch.equal(test.keep,short.keep)
        assert torch.equal(test.score[:,:4+k], full.score[:,:4+k])
        assert torch.equal(test.score[:,4+k:], short.score[:,4+k:])
        assert torch.equal(test.score,m.read_panel(net,x,grid,energy,k).score)


def test_paired_contrast_averages_seeds_before_resampling():
    a = np.array([[True,False],[False,True]])
    b = ~a
    x = report.contrast(a,b)
    assert x["points"] == 0 and x["low"] is None and x["high"] is None
    assert x["gains"] == x["losses"] == [1,1]
    assert report.ratio(np.zeros(4),np.zeros(4))["points"] is None


def test_mechanism_condition_and_reverse_harms():
    v = np.zeros((2,3,len(report.METHODS),8),dtype=bool)
    v[:,2,:,1] = True
    v[:,2,0,4:] = True  # Excluded by an already correct source.
    v[0,0,0,4] = True
    v[1,0,3:6,7] = True
    m = report.mechanism(v)
    assert m["groups"] == [2,2] and m["recipients"] == 16
    assert m["both_only"]["by_seed_counts"] == [1,0]
    assert m["reverse_all"]["by_seed_counts"] == [0,1]
    assert m["interaction"]["points"] == 0.
    assert m["both_only"]["points"] == 6.25
    for key in ("paired_minus_left", "paired_minus_right", "paired_minus_without"):
        assert m[key]["by_seed_counts"] == [1, -1]


def test_positive_factorial_from_neither_is_not_a_paired_win():
    v = np.zeros((2,2,len(report.METHODS),8),dtype=bool)
    v[:,:,report.METHODS.index("without"),4:] = True
    m = report.mechanism(v)
    assert m["interaction"]["points"] == 100.
    assert m["paired_minus_without"]["points"] == -100.
    assert m["paired_minus_left"]["points"] == m["paired_minus_right"]["points"] == 0.


def test_timing_order_and_completeness():
    timings = {seed:{m: {"seconds":[seed*.016]*12} for m in report.TIMED}
               for seed in (53,17)}
    by_name = report.times_by_seed(timings)
    assert set(by_name) == set(report.TIMED) and len(by_name) == 9
    assert by_name["paired"] == pytest.approx({"17":17., "53":53.})
    timings[53].pop("fixed_3")
    with pytest.raises(ValueError,match="incomplete timing"):
        report.times_by_seed(timings)


def test_deduplication_and_corruption_guard(tmp_path):
    shape = 2,len(report.METHODS),8
    ids = np.broadcast_to(np.arange(8),shape).copy()
    ids[:,:,5] = 4
    e = np.zeros(shape)
    e[:,:,5] = -1.
    keep = np.ones(shape,dtype=bool)
    keep[:,:,4] = False
    value = np.zeros(shape)
    value[:,:,4:] = 1.
    action = np.zeros((*shape[:2],4))
    action[:,-5:] = -1
    edges = np.array([[[0,1],[1,2],[2,3],[3,0]]]*2)
    d = dict(energy=e, keep=keep, scores=value, winner=np.full(shape[:2],5),
             rms=np.where(action<0,0,.60), edges=edges, action=action)
    flags = np.ones(shape,dtype=bool)
    extra = dict(first=ids, strict=flags, exact=flags, shortest=flags, layout=np.arange(2))
    def store():
        np.savez(tmp_path/"decisions.npz",**d)
        np.savez(tmp_path/"groups.npz",**d,**extra)
    store()
    assert report.checked_arrays(tmp_path,2)["selected"].all()
    d["winner"][:] = 4
    store()
    with pytest.raises(ValueError,match="winner drift"):
        report.checked_arrays(tmp_path,2)


def test_complete_twelve_policy_synthetic_panel(monkeypatch, tmp_path):
    """Run the actual panel assembly with a tiny analytic replacement for EBR."""
    m, runner = evaluation(monkeypatch), tiny_module(monkeypatch)
    monkeypatch.setattr(torch.cuda, "manual_seed", torch.random.default_generator.manual_seed)
    monkeypatch.setattr(torch, "autocast", lambda *_args, **_kw: nullcontext())
    torch.manual_seed(2026)
    embedding = torch.randn(6,32)
    base = SimpleNamespace(training=False, decode=lambda z:z[...,:6])
    m.embeddings = runner.embeddings = lambda base,x,k:embedding[x].repeat(k,1,1)
    m.fresh, m.energy = runner.fresh, runner.energy
    m.log_stablemax = runner.log_stablemax
    m.step = lambda base,z,x:runner.step(base,z,x,.4*torch.randn_like(z))
    m.generate = runner.generate
    m.source_bank = lambda *args: {k:v for k,v in m.first_wave(*args).items() if k != "z"}
    reader0 = reader.Reader("private",shape=(4,5))
    nets = {arm:pg_model.Generator(32,6,(4,5)) for arm in pg_model.ARMS}
    x = torch.randint(0,6,(2,20))
    out = m.panels(base, reader0, nets, x, draw=721, parity=True)
    grid = out.pop("grids")
    assert grid.shape == (2,12,8,20)
    flags = (grid == grid[:,:1,4:5]).all(-1)
    first = (grid[:,:,:,None] == grid[:,:,None,:]).all(-1).argmax(-1)
    np.savez(tmp_path/"decisions.npz",**out)
    np.savez(tmp_path/"groups.npz",**out, first=first, layout=np.arange(2),
             strict=flags, exact=flags, shortest=flags)
    checked = report.checked_arrays(tmp_path,2)
    assert checked["available"][:,0].all()
