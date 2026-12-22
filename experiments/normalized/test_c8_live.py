"""Small CPU-only prediction fixtures. No labels or trained models."""
import numpy as np
import pytest
import torch

from . import c8_live as c
from .test_mix_eval import Ops, example


def run(n, repeat=0, tied=False, baseline=False):
    x,reader = example(n)
    models = {"a":Ops(0)}
    if not baseline:
        models["b"] = Ops(0 if tied else 1)
    data,timing = c.deploy(models["a"],models,reader.reader,x,repeat,tied,baseline)
    return data,timing,models


def test_all_policies_live_rotation_padding_and_work(monkeypatch):
    calls = []
    worker = c.mix.live
    def track(ops,anchor,donors,reader,x,seed,name):
        calls.append(("ab"[anchor.shift]+"ab"[donors[0].shift],seed))
        return worker(ops,anchor,donors,reader,x,seed,name)
    monkeypatch.setattr(c.mix,"live",track)
    n = 3*c.BATCH+1
    data,t,models = run(n,repeat=2)
    g,idx = c.validate(data,2,False)
    assert g.shape==(n,4,8,12) and idx.shape==(n,4,3)
    assert data["policies"].tolist()==["aa","ab","ba","bb"]
    assert data["selectors"].tolist()==["local","vote","energy"]
    assert data["draws"].tolist()==[287700000,287700100,287700200,287700300]
    assert calls[:4]==[(k,287700000) for k in c.POLICIES]
    assert len(calls)==20
    for i,seed in enumerate(data["draws"]):
        assert calls[(i+1)*4:(i+2)*4]==[(k,seed) for k in c.POLICIES[i:]+c.POLICIES[:i]]
    assert models["a"].work==models["b"].work==5*2*c.BATCH*336
    assert t["padded"]==15 and t["batch"]==16 and t["repeat"]==2
    assert t["executed_per_live_policy"]==4*c.BATCH*336
    assert t["logical_depth"]==42 and t["serial_depth"]==84 and t["per_policy_steps"]==336
    assert all(t["probes"].values()) and t["probes"]["role_halves"]
    for k in c.POLICIES:
        live = t["live"][k]
        assert live["layouts"]==n and live["batches"]==4
        clock = live["ms_per_layout"]
        assert clock["total"]==pytest.approx(clock["first"]+clock["second"]+clock["reader"])
    assert np.array_equal(g[:,1,:4],g[:,0,:4]) and np.array_equal(g[:,1,4:],g[:,3,4:])
    assert np.array_equal(g[:,2,:4],g[:,3,:4]) and np.array_equal(g[:,2,4:],g[:,0,4:])
    assert not np.array_equal(g[:,0],g[:,3])


def test_tied_identity_and_baseline_repeat():
    data,t,_ = run(7,repeat=1,tied=True)
    c.validate(data,1,True)
    base,bt,models = run(7,repeat=1,baseline=True)
    g,choice = c.validate(base,1,False,True)
    assert g.shape==(7,1,8,12) and choice.shape==(7,1,3)
    assert t["probes"]["tied_equal"] and set(bt["live"])=={"aa"}
    assert models["a"].work==2*c.BATCH*336
    for key in c.FIELDS:
        assert all(np.array_equal(data[key][:,i],base[key][:,0]) for i in range(4))
    other,_,_ = run(7,repeat=0,baseline=True)
    assert not np.array_equal(other["energy"],base["energy"])
    with pytest.raises(ValueError,match="archive"):
        c.validate(base,0,False,True)
    data["score"][0,2,0]+=1
    with pytest.raises(ValueError,match="tied"):
        c.validate(data,1,True)


def test_tampered_archives():
    source,_,_ = run(3)
    for field in ("grids","energy"):
        for p,k in ((1,1),(1,5),(2,0),(2,7)):
            data = {**source, field:source[field].copy()}
            data[field][0,p,k] = (data[field][0,p,k]+1)%6
            with pytest.raises(ValueError,match="role half"):
                c.validate(data,0,False)
    for selection in range(3):
        data = dict(source,choices=source["choices"].copy())
        data["choices"][0,0,selection]^=1
        with pytest.raises(ValueError,match="nominations"):
            c.validate(data,0,False)
    for key,bad in (("draws",np.array([87700000.0])),("grids",source["grids"].astype(np.int32)),
                    ("selectors",np.asarray(("vote","local","energy"))),
                    ("policies",np.asarray(("aa","ba","ab","bb"))),
                    ("energy",np.full_like(source["energy"],np.inf)),
                    ("score",np.full_like(source["score"],np.nan))):
        with pytest.raises(ValueError):
            c.validate({**source,key:bad},0,False)
    with pytest.raises(ValueError):
        c.validate({**source,"labels":np.empty(0)},0,False)


def test_whole_grid_vote_and_stable_first_tie():
    # Two answers have three votes each. The second has a lower-energy
    # representative. The reader ties two eligible grids at slots one and six.
    data = dict(grids=np.array([1,1,1,2,2,2,3,4],np.uint8).reshape(1,1,8,1),
                energy=np.array([7,5,5,3,4,4,1,1],np.float32).reshape(1,1,8),
                score=np.array([99,9,10,6,7,7,9,5],np.float32).reshape(1,1,8),
                keep=np.array([0,1,0,1,0,0,1,1],bool).reshape(1,1,8),
                choices=np.array([[[1,3,6]]],np.uint8),draws=np.array([87700000],dtype=np.int64),
                policies=np.array(["aa"]),selectors=np.asarray(c.SELECTORS))
    c.validate(data,0,True,True)
    data["keep"][0,0,2]=True
    with pytest.raises(ValueError,match="representative"):
        c.validate(data,0,True,True)


def test_warm_replay_and_live_invariants(monkeypatch):
    worker = c.mix.live
    def bad(*args):
        row,t = worker(*args)
        row["score"][0,0]+=len(trace)
        trace.append(1)
        return row,t
    trace = []
    monkeypatch.setattr(c.mix,"live",bad)
    with pytest.raises(ValueError,match="warm replay"):
        run(c.BATCH)
    monkeypatch.setattr(c.mix,"live",worker)
    x,reader = example(c.BATCH)
    with pytest.raises(ValueError,match="tied"):
        c.deploy(Ops(0),{"a":Ops(0),"b":Ops(1)},reader.reader,x,0,True)
    for r in (-1,3,.1,True):
        with pytest.raises(ValueError,match="repeat"):
            c.deploy(Ops(0),{"a":Ops(0),"b":Ops(1)},reader.reader,x,r,False)
