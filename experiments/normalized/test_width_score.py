"""Synthetic-only tests of the W1 read, commitment and grading boundary."""
import json
import numpy as np
import pytest
import torch

from . import width_score as w


def test_disjoint_weights_and_clocks():
    assert w.columns("w4d84",1)==[152,153,154,155]
    assert w.columns("save_w4d84",0)==[0,1,2,3,32,33,34,35,64,65,66,67]
    assert w.columns("mix_w8d42",2)==[208,209,210,211,36,37,38,39]
    assert w.columns("mix_w8d42",2,2)==[208,209,210,211,124,125,126,127]
    assert w.columns("save_w16d84",2)==list(range(208,224))+list(range(240,256))
    for anchor in range(3):
        plans=list(w.plans(anchor))
        assert len(plans)==len({p[2] for p in plans})==31
        for key,pos,name,cols in plans:
            assert len(cols)==len(set(cols)) and 0<=min(cols)<=max(cols)<264
            assert pos//2==anchor if key in w.stats.MIXED else pos==anchor
    for bad in ("save_w8d168","mix_w4d42","w64d21"):
        with pytest.raises(ValueError):
            w.columns(bad,0)


def test_ties_and_reference_replay():
    reader=w.selection.LocalReader(shape=(2,2)).eval()
    x=torch.zeros((17,4),dtype=torch.int32)
    g=np.broadcast_to(np.array([1,1,3,3,5],np.uint8)[None,:,None],(17,5,4)).copy()
    e=np.broadcast_to(np.array([2,1,1,1,0],np.float32),(17,5)).copy()
    with pytest.raises(ValueError):
        w.decide(reader,x,g,e)
    reader.clock.zero_()
    scores,keep,choices=w.decide(reader,x,g,e)
    assert (choices==[4,1,4]).all() and (keep==[0,1,1,0,1]).all()
    choices[-1,1]=0
    with pytest.raises(ValueError,match="choices"):
        w.validate(g,e,scores,keep,choices)
    keep[-1,3]=True
    with pytest.raises(ValueError,match="duplicate"):
        w.validate(g,e,scores,keep,choices)


def test_all_directions_round_trip(monkeypatch,tmp_path):
    n=2
    x=torch.full((n,4),2,dtype=torch.int32)
    g=np.full((n,264,4),2,np.uint8)
    g[1,36:,0]=5
    e=np.broadcast_to(np.arange(264,dtype=np.float32),(n,264)).copy()
    reader=w.selection.LocalReader(shape=(2,2)).eval()
    reader.clock.zero_()
    monkeypatch.setattr(w,"panel",lambda *a:(g,e))
    monkeypatch.setattr(w.stats,"report",lambda t:t)
    seal=dict(fits=[],decisions=w.choices(tmp_path,[],[],[reader]*3,x))
    assert len(seal["decisions"])==9
    class Maze:
        @staticmethod
        def score_maze(x,p,y):
            return {"shortest_path":np.array_equal(p,y)}
    answers=x.numpy().copy()
    answers[1,0]=5
    scored=w.replay(tmp_path,[],seal,x.numpy(),answers,Maze)
    assert set(scored)==set(w.stats.POLICIES)
    assert scored["w4d42"].shape==(3,3,n,4,3)
    assert scored["mix_w8d42"].shape==(6,3,n,4,3)
    assert not scored["w4d42"][0,:,1].any()
    assert scored["mix_w8d42"][0,:,1,3].all()
    assert scored["w4d42"][1:,:,1].all()
    json.dumps(seal,allow_nan=False)
    (tmp_path/seal["decisions"][-1]["name"]).write_bytes(b"changed")
    with pytest.raises(ValueError,match="decisions changed"):
        w.reopen(tmp_path,seal,2,2)
