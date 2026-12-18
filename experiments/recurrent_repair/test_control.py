"""Synthetic inputs and accounting only. No local model calls."""
import numpy as np
import torch
from .snapshot import transform, ARMS
from .control import PLAIN, PRIOR, simple, purchase_cost, fund


def test_snapshot_isolation():
    p = torch.rand(12,5,81,9).softmax(-1)*.92
    x = torch.ones(12,81,dtype=torch.long)
    for k in ARMS:
        _,safe,_ = transform((x,p,None),k)
        assert torch.equal(safe[:,2],p[:,2])
        assert torch.allclose(safe.sum(-1),p[:,2:3].sum(-1))
        assert torch.equal(safe[:,0],p[:,2])==(k=="repeat")


def test_simple():
    p = torch.rand(11,3,81,9).softmax(-1)
    x = torch.ones(11,81,dtype=torch.int)
    x[:,:25] = 9
    maps = torch.randn(4,81,81)
    for k in (*PLAIN,*PRIOR):
        z = simple(k,x,p,maps)
        assert ((z!=x[:,None]).sum(-1)==5).all()
        assert (z[:,:,:25]==9).all()
        assert ((z[:,0]!=z[:,1]).sum(1)==1).all()
        assert z.min()>=1 and z.max()<=10


def test_funding_and_ceiling():
    names = ("double-17","single-17","cache-17")
    active = np.ones((3,128),bool)
    remaining = np.full((3,2),640)
    work = np.full(active.shape,6,np.int16)
    for t in range(31):
        cost = purchase_cost(names,t)
        m = fund(active,np.arange(128),remaining,cost,work)
        work += m*cost[:,None]
        assert np.all(work.reshape(3,2,64).sum(-1)+remaining==1024)
        assert work.max()<=126 and remaining.min()>=0
        if t==2:
            assert work[:,63].tolist()==[18,14,18]
            assert m[:,63].all() and m[:,0].tolist()==[False,True,False]
        active = m
    assert (remaining==0).all()
    work.fill(124)
    remaining.fill(640)
    assert not fund(np.ones_like(active),np.arange(128),remaining,purchase_cost(names,4),work).any()


def test_cache_order(monkeypatch):
    from . import control
    x = torch.ones(8,81,dtype=torch.long)
    h = torch.randn(8,3,81,9).softmax(-1)
    rows = torch.arange(8)
    nets = {k:torch.randn(8,1,81,9) for k in (("parent",17),("power",17),("repeat",17))}
    monkeypatch.setattr(control,"predict",lambda net,*args:(net,None))
    for keys in (("double-17","power-17","repeat-17","cache-17"),
                 ("cache-17","power-17","double-17"),("cache-17",)):
        stored = {}
        control.requests(keys,x,h,rows,nets,True,stored,8)
        assert torch.equal(stored[17],nets["parent",17][:,-1].softmax(-1))
        assert torch.equal(control.requests(("cache-17",),x,h,rows,nets,False,stored,8)[0][0],
                           control.propose(x,h[:,2],stored[17],"shift-4"))


def test_control_evidence():
    from .control_report import read, FILES, HERE, rebuild, load, SEEDS
    from .plot import controls, replication
    from .review import review

    result = read(FILES/"controls.json")
    assert result==rebuild()
    assert result["resources"]["total"]==12551
    assert result["gates"]==dict(history=False,recheck=True,learned_over_rules=True,
                                 second_read=True,second_copy=True)
    assert (HERE/"controls.svg").read_text()==controls(result)
    assert (HERE/"replication.svg").read_text()==replication(read(FILES/"replication.json"))
    audit = review()
    assert read(FILES/"review.json")==audit
    _,data = load("control_run",4)
    for i,s in enumerate(SEEDS):
        summary = audit["challenge"][str(s)]
        assert summary["wins"]==result["comparisons"]["double/single"]["wins"][i]
        assert summary["losses"]==result["comparisons"]["double/single"]["losses"][i]
        assert summary["b_had_errors"]<=summary["new_from_b"]<=summary["wins"]
        assert summary["late"]==result["details"][f"double-{s}"]["trial"]["n"]
        for pair,e in result["comparisons"].items():
            arm = pair.split("/")[1]
            k = arm if arm in ("current",*result["chosen"]) else f"{arm}-{s}"
            pairs = np.array([[w["policies"][name]["correct"] for r in data for w in r["waves"]]
                              for name in (f"double-{s}",k)])
            assert int((pairs[0]>pairs[1]).sum())==e["wins"][i]
            assert int((pairs[0]<pairs[1]).sum())==e["losses"][i]
