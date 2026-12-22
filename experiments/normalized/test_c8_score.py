"""Exercise role sharing, complete deployment and decision seals on tiny synthetic data."""
import copy
import json
import numpy as np
import pytest
import torch

from . import c8_score as c
from .test_c8_energy import fixture
from .test_mix_eval import Ops, example


def test_native_fold_and_memory_sharing():
    head=c.c8_energy.install(fixture(),True,44)
    state=head.state_dict()
    ckpt=dict(step=50000,model=state,ema=dict(mu=.999,shadow=state))
    a,b=fixture(),fixture()
    a.load_state_dict(c.fold(ckpt,"a")["model"],strict=True)
    b.load_state_dict(c.fold(ckpt,"b")["ema"]["shadow"],strict=True)
    corrupted=copy.deepcopy(b)
    with torch.no_grad():
        corrupted.model.inner.level.energy.layers[0].mlp.up_proj.weight.mul_(2)
    with pytest.raises(ValueError,match="non-projection"):
        c.share(a,corrupted)
    with pytest.raises(ValueError,match="unexpectedly identical"):
        c.share(a,a)
    assert c.share(a,b)==c.c8_energy.count(head)
    assert len({id(p) for model in (a,b) for p in model.parameters()})==len(state)


def test_sealed_comparison(tmp_path):
    tokens,net=example(3)
    roles={arm:dict(a=Ops(0),b=Ops(2 if arm.startswith("split") else 0))
           for arm in ("original",*c.ARMS)}
    records=c.run_predictions(tmp_path,tokens,Ops(0),roles,net.reader)
    assert len(records)==15
    seal=dict(records=records)
    json.dumps(seal,allow_nan=False)
    class Maze:
        @staticmethod
        def score_maze(x,p,y):
            return dict(shortest_path=np.array_equal(p,y))
    inputs=tokens.numpy()
    v,o,changes=c.replay(tmp_path,seal,inputs,inputs,Maze)
    assert v.shape==(4,4,3,3,4,3) and o.shape==(1,3,3,4,3)
    assert (v[:2]==v[:2,:1]).all()
    assert all(r["slots_changed"]==0 for arm in c.ARMS[:2] for r in changes[arm])
    assert all(len(val)==3 for val in changes.values())
    seal["records"]=records[:-1]+records[:1]
    with pytest.raises(ValueError,match="unexpected deployment"):
        c.replay(tmp_path,seal,inputs,inputs,Maze)
    seal["records"]=records
    (tmp_path/"original-0.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="changed candidates"):
        c.replay(tmp_path,seal,inputs,inputs,Maze)


def test_reference_and_controls():
    v=np.zeros((4,4,3,1000,4,3),bool)
    original=np.zeros((1,3,1000,4,3),bool)
    original[:,:,0:500]=True
    report=c.compare(v,original)
    assert not report["passes"]
    assert report["first_draw_original"]["n"]==1000
    assert report["original"]["correct"]["local"]==[1500]*3
    assert report["contrasts"]["split_pair_mix_vs_original"]["available_exact"]["change_pp"]==-50
