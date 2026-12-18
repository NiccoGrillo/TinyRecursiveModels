"""Check the frozen policies and reconstruct the new evaluation without inference."""
import numpy as np
import pytest
import torch

from .proposals import propose
from .policy import plan
from .replicate import FULL, different_site
from .replication_report import (read, FILES, SEEDS, B, COUNT, aggregate, ledger,
                                 membership, name, reads, resources)


def test_pivot_alternative():
    p = torch.rand(12,81,9).softmax(-1)
    q = torch.rand_like(p).softmax(-1)
    x = torch.ones(12,81,dtype=torch.long)
    x[:,:22] = 4
    a = propose(x,p,q,"shift-4")
    b = different_site(x,p,q,a)
    assert torch.equal(a[:,0],b[:,0])
    assert (b[:,:,:22]==4).all()
    assert ((b!=x[:,None]).sum(-1)==5).all()
    assert ((b[:,0]!=b[:,1]).sum(-1)==2).all()
    assert ((a[:,1]!=b[:,1]).sum(-1)==2).all()


def test_standalone():
    _,records = ledger("policy")
    checks = records[0]["checks"]
    assert records[0]["rows"]==B and records[0]["split"]=="cal"
    assert set(checks)==set(FULL) and len(checks)==21
    for k,item in checks.items():
        old,plan_reads = plan(k)
        assert old==(k in ("current","mean-fixed") or k.startswith(("parent-","pooled-")))
        assert plan_reads==tuple(0 if f=="start" else 2 for f in reads(k))
        assert item["physical_steps"]>=item["work"] and item["physical_steps"]%64==0
        assert item["physical_reads"]>=item["reads"] and item["physical_reads"]%64==0
        assert bool(item["reads"])==bool(plan_reads)
    with pytest.raises(ValueError):
        plan("no-policy")


def test_replication():
    assert len(membership())==COUNT
    result = read(FILES/"replication.json")
    jobs = {k:ledger(k)[0] for k in ("bank","train","pilot","evaluate","proposal","policy")}
    jobs["replicate"],raw = ledger("replicate")
    waves = [r for f in raw for r in f["waves"]]
    assert dict(aggregate(waves),resources=resources(jobs))==result
    assert result["resources"]["total"]==8762
    assert result["gates"]==dict(replication=True,first_pair=False,competing=False,
                                 history=False,two_rounds=True)
    for pair,obs in result["comparisons"].items():
        a,b = pair.split("/")
        for i,s in enumerate(SEEDS):
            side = [np.array([w["policies"][name(k,s)]["correct"] for w in waves]) for k in (a,b)]
            assert obs["wins"][i]==(side[0]>side[1]).sum()
            assert obs["losses"][i]==(side[0]<side[1]).sum()
    for arm in ("other","parent"):
        for i,s in enumerate(SEEDS):
            rows = [w["policies"][name(arm,s)]["trial"]["exact"] for w in waves]
            only = sum(int((np.asarray(v[0])<v[1]).sum()) for v in rows)
            assert result["policies"][arm]["trial"]["b_only"][i]==only
