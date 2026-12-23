"""Exercise the actual C10 live loop with tiny random states and the real A3 reader."""
import numpy as np
import pytest
import torch

from . import c10_live as live
from .test_c10_roll import Model,Codes,Ops
from .test_mix_eval import example


@pytest.fixture(scope="module")
def record():
    x,reader = example(live.BATCH+3)
    originals = {k:Model() for k in live.mix.SEEDS}
    models = {k:(Model(True),Codes()) for k in live.ARMS}
    ops = Ops()
    return live.deploy(ops,originals,models,reader.reader,x,2)


def test_sampling_guard_and_readout(record):
    data,timing = record
    live.validate(data,2,19,12)
    assert set(timing["live"])==set(live.LIVE)
    assert timing["executed_per_live_policy"]==32*336 and timing["padded"]==13
    assert (data["masks"].sum(-1)==[3,2]).all()
    assert data["early"].shape==(19,2,4,12)
    assert data["draws"].tolist()==[287700000,287700100]
    assert data["choices"].shape==(19,len(live.NAMES),4)
    for k in ("next","previous"):
        assert np.array_equal(data["grids"][:,0],data["grids"][:,live.NAMES.index(k)])
    assert not np.array_equal(data["energy"][:,0,4:],data["energy"][:,live.NAMES.index("slots"),4:])
    assert not np.array_equal(data["energy"][:,live.NAMES.index("shuffle"),4:],
                              data["energy"][:,live.NAMES.index("slots"),4:])


@pytest.mark.parametrize("key,idx,msg",[
    ("choices",(2,4,3),"choices"), ("choices",(0,0,0),"choices"),
    ("grids",(0,-1,0,0),"first four"),("masks",(1,0,0,0),"protected slots"),
    ("energy",(0,live.NAMES.index("cycle1"),6),"invalid cycle"),
    ("constant_keep",(0,3,7),"duplicate")])
def test_corruptions_fail(record,key,idx,msg):
    data,_ = record
    v = data[key].copy()
    if v.dtype==np.bool_:
        v[idx] = not v[idx]
    elif key=="grids":
        v[idx] = (int(v[idx])+1)%6
    else:
        v[idx] += 1
    with pytest.raises(ValueError,match=msg):
        live.validate({**data,key:v},2,19,12)


def test_guard_retirement_is_for_the_whole_start(record):
    data,_ = record
    e = data["energy"].copy()
    lane = np.argmin(data["masks"][0,0,0])
    e[0,live.NAMES.index("guard"),4+lane] += 100
    with pytest.raises(ValueError,match="protected start"):
        live.validate({**data,"energy":e},2,19,12)
