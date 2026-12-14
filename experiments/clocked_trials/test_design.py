"""Synthetic tests of observation, routing and timing only."""
from types import SimpleNamespace
import numpy as np
import torch

from .clock import eligible,Log
from .restart import select,direction
from .trial import hypotheses,difference
from experiments.decision_stability.model import State


def test_cutoff_and_full_host_outputs():
    assert eligible([1.,2.,3.],.9)==-1
    assert eligible([1.,2.,3.],2.)==1
    assert eligible([1.,2.,3.],9.)==2
    log = Log.__new__(Log)
    log.rows = [(t,np.full((64,81),i),np.full(64,i+1),i+1)
                for i,t in enumerate([900.,1250.,1600.,1600.01,2100.])]
    log.info = {}
    snapshots = log.score(np.full((64,81),2))
    assert snapshots["checkpoints"]["2"]["correct"]==[81]*64
    assert "-1" not in snapshots["checkpoints"]
    assert snapshots["totals"][3]==4*64


def test_accept_order_and_fallback_ties():
    v = torch.tensor([[-2.,0.,9.],[-5.,-1.,-1.],[.1,10.,11.]])
    assert select(v).tolist()==[1,1,0]


def test_resets_only_mutable_high_vectors():
    h = torch.tensor([1.,2.,3.,1.])
    initial = lambda b:State(h.repeat(2,82,1),torch.ones(2,82,4))
    model = SimpleNamespace(initial=initial,inner=SimpleNamespace(H_init=h,puzzle_emb_len=1))
    inputs = torch.ones(2,81,dtype=torch.long)
    inputs[:,1::2] = 4
    b = dict(inputs=inputs)
    s = direction(model,b,torch.randn(2,81,4))
    assert torch.equal((s.z_H[:,1:]!=h).any(2),inputs==1)
    assert torch.allclose(s.z_H.norm(dim=2),h.norm())
    assert torch.equal(s.z_L,initial(b).z_L) and (s.z_H[:,0]==h).all()


def test_transfer_changes_which_site_not_the_parent():
    x = torch.ones((3,81),dtype=torch.int32)
    x[:,1] = 3
    p = torch.zeros(3,81,9)
    p[:,:,2] = .5+torch.arange(81)/200
    p[:,:,4] = 1-p[:,:,2]
    y = p.clone()
    y[0,4],y[1,2],y[2,5] = 0,0,0
    signal = difference(p,y)
    original = x.clone()
    piv = torch.zeros(3,dtype=torch.long)
    new,chosen,r = hypotheses(x,p,piv,signal,"response",1,None)
    assert chosen.tolist()==[4,2,5]
    assert torch.equal(x,original) and ((new!=x[:,None]).sum(2)==1).all()
    assert torch.equal(new[torch.arange(3),0,chosen],torch.full((3,),4))
    assert (hypotheses(x,p,piv,signal,"avoid",1,None)[1]==2).all()
    shuffled = hypotheses(x,p,piv,signal,"shuffle",1,np.random.default_rng(42))[2]
    assert sorted(shuffled.tolist())==sorted(r.tolist())
