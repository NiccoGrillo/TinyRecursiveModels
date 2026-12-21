"""Synthetic CPU fixtures only. No weights or optimizers."""
import torch
from types import SimpleNamespace
import pytest
from . import c5_bank as b, c5_objective as o


def test_select_plan():
    v=torch.ones((49152,4),dtype=torch.bool)
    v[b.LIMIT:b.LIMIT+1519]=False
    v[b.LIMIT+1519:b.LIMIT+4000,0]=False
    ix=b.select_rows(v)
    assert ix.min()==b.LIMIT and ix.unique().numel()==sum(b.GROUPS)
    assert not v[ix[:1519]].any()
    assert v[ix[-1536:]].all()
    assert torch.equal(ix,b.select_rows(v))
    v[b.LIMIT]=True
    with pytest.raises(ValueError):
        b.select_rows(v)
    first,second=o.plan(),o.plan()
    for _ in range(20):
        s,i,r,d=next(first)
        t,j,q,e=next(second)
        assert s==t and d==e and torch.equal(i,j) and torch.equal(r,q)
        assert len(i)==8 and (i<1519).sum()==4 and (i>=3055).sum()==2
    assert o.rate(200)==pytest.approx(.00035) and o.rate(o.STEPS)==pytest.approx(.000035)


def test_paired_loss():
    valid=torch.zeros(4,7,dtype=torch.bool)
    p=torch.zeros(4,7,3,3,6)
    y=torch.ones((4,3),dtype=torch.long)
    grid=torch.zeros(4,7,3,dtype=torch.uint8)
    bank=dict(x=y,y=y,grid0=grid,grid1=grid,valid0=valid.clone(),valid1=valid.clone(),p0=p,p1=p+1)
    bank["valid0"][[0,1],4]=True
    bank["valid1"][[0,2],4]=True
    batch=o.sample(bank,torch.arange(4),torch.tensor([0,1,1,0]))
    assert o.weights(batch,"full").tolist()==[1,13,5,17]
    assert torch.equal(o.weights(batch,"full"),o.weights(batch,"private"))
    assert o.weights(batch,"standard").tolist()==[1]*4
    pred=grid[:,0]
    other=pred.clone()
    other[:,0]=2
    flag=torch.tensor([False,True,True,False])
    goal=o.target(batch,pred,other,torch.zeros_like(flag),flag)
    assert goal.tolist()==[[0,0,0],[2,0,0],[0,0,0],[1,1,1]]
    # Valid alternative wins over a different reference, invalid near-misses excluded.
    assert torch.equal(o.target(batch,pred,other,torch.ones_like(flag),flag),pred.long())
    out=SimpleNamespace(logp=torch.full((4,3,6),-1.),intermediate=torch.full((4,3,6),-2.))
    assert o.objective(out,goal,batch,"private")[0].item()==pytest.approx(3.6)
