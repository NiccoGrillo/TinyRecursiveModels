"""CPU fixtures for the schedule, batch alignment and diagnostic. No optimizer."""
import numpy as np
import pytest
import torch

from .selection import Selector
from .train_selector import SEEDS, batch, diagnostic, learning_rate, plan


def test_plan():
    common = plan(17)[1]
    for seed in SEEDS:
        draws, reserved = plan(seed)
        assert draws.shape == (9600,10) and np.array_equal(reserved,common)
        assert not np.isin(draws, reserved).any()
        expected = np.setdiff1d(np.arange(1000),reserved)
        np.testing.assert_array_equal(np.sort(draws.reshape(12,800,10),axis=1),
                                      np.broadcast_to(expected[None,:,None],(12,800,10)))
        assert np.array_equal(draws,plan(seed)[0])
        assert not np.array_equal(draws[:,0],draws[:,1])
    assert not np.array_equal(plan(17)[0],plan(53)[0])
    with pytest.raises(ValueError):
        plan(21)


def test_rates_and_initialization():
    assert learning_rate(1) == pytest.approx(.001/400)
    assert learning_rate(400) == pytest.approx(.001)
    assert learning_rate(9600) == pytest.approx(.00008)
    with pytest.raises(ValueError):
        learning_rate(0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(310017)
        full = Selector("full").state_dict()
        torch.manual_seed(310017)
        local = Selector("local").state_dict()
        assert all(torch.equal(t,local[k]) for k,t in full.items() if ".blocks." not in k)


def test_index_and_diagnostic(tmp_path):
    g = torch.ones(10,12,8,3,6,dtype=torch.uint8)
    ref = torch.ones(12,6,dtype=torch.uint8)
    e = torch.zeros(10,12,8,3)
    g[1:,1:,5,2] = 4
    e[:,:,5,2] = -1
    data = (ref,ref,g,e)
    _,_,subset,energy = batch(data,torch.tensor([0,2]),torch.tensor([2,4]))
    assert subset[0,5,2,0]==1 and subset[1,5,2,0]==4 and (energy[:,5,2]==-1).all()
    result = diagnostic(Selector("scalar",shape=(2,3)),data,torch.arange(12),tmp_path/"d.npz")
    assert result["mixed"] == 99 and result["available"] == 120
    assert result["exact"] == result["energy"] == 21
    with np.load(tmp_path/"d.npz") as f:
        assert (f["pick"]==21).all()
