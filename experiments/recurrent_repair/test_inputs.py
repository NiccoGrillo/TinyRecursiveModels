"""Synthetic transforms only. Actual model checks are in Isambard training jobs."""
import hashlib
import numpy as np
import torch

from experiments.live_pairing.report import membership as previous, sha, read
from .bank import HERE, flags
from .model import observations, ARMS, sender, grids, objective
from .train import learning_rate, longer


def test_lineage():
    f = read(HERE/"cohort.json")
    assert f["generator"]==sha(HERE/"inputs.py")
    assert f["ids"]==sha(HERE/"ids.json.gz")
    ids = read(HERE/"ids.json.gz")
    assert {k:len(v) for k,v in ids.items()}==f["sizes"]==dict(train=196608,cal=16384,test=49152)
    names = sum(ids.values(),[])
    assert hashlib.sha256("".join(names).encode()).hexdigest()==f["order"]
    new = set(names)
    assert len(new)==262144
    assert f["live"]==sha(HERE.parent/"live_pairing/cohort.json")
    assert f["prefix"]==read(HERE.parent/"live_pairing/cohort.json")["source"]
    old = set(previous())
    old.update(read(HERE.parent/"symbol_pairing/ids.json.gz"))
    old.update(set.union(*map(set,read(HERE.parent/"released_digits/ids.json.gz").values())))
    assert len(old)==172032 and old.isdisjoint(new)


def test_wrong_and_missing():
    x = np.ones((5,81),int)
    x[:,1] = 4
    y = np.full_like(x,2)
    y[:,1] = 4
    h = np.zeros((5,5,81,9),np.float32)
    h[:,:,:,0] = .5
    h[:,:,1,6] = .9
    h[1:,:,0,1] = .50001
    h[3,0,0,1] = 0
    h[3,0,2,1] = .9
    a = y.copy()
    a[1:,0] = 3
    a[2] = y[2]
    hard,missing = flags(dict(x=x,y=y,hist=h,prior=a))
    assert hard.tolist()==[False,True,False,True,True]
    assert missing.tolist()==[False,True,False,False,True]
    assert h.astype(np.float16)[1,0,0].argmax()==0 and h[1,0,0].argmax()==1


def test_observation_isolation():
    gen = torch.Generator().manual_seed(110)
    x = torch.randint(1,11,(5,81),generator=gen)
    h = torch.rand(5,5,81,9,generator=gen)
    h /= h.sum(3,keepdim=True)
    flipped = h[:,:].index_select(1,torch.tensor([0,1,2,4,3]))
    order = torch.randperm(9,generator=gen)
    name = torch.cat((torch.tensor([0,1]),2+order.argsort()))
    other = h.clone()
    other[:,4] = other[:,4].roll(1,0)
    for arm in ARMS:
        z = observations(x,h,arm)
        assert z.shape==(5,2,9,81,16)
        assert torch.equal(z.index_select(2,order),observations(name[x],h.index_select(3,order),arm))
        changed = observations(x,other,arm)
        if arm=="parent":
            assert torch.equal(z,changed)
        if arm in ("exchange","independent","static"):
            assert torch.equal(z.flip(1),observations(x,flipped,arm))
            assert torch.equal(z[:,0],changed[:,0])
            assert not torch.equal(z[:,1],changed[:,1])
        else:
            assert torch.equal(z,observations(x,flipped,arm))


def test_delay_and_head():
    h = torch.arange(24).reshape(3,2,4)
    assert torch.equal(sender(h,h,h,"static"),sender(h,h,h,"exchange"))
    assert torch.equal(sender(h,h+1,h+2,"independent"),h+2)
    assert torch.equal(sender(h,h+1,h+2,"static"),h.flip(1)+1)
    assert torch.equal(sender(h,h+1,h+2,"exchange"),h.flip(1))
    x = torch.ones(3,81,dtype=torch.long)
    x[:,0] = 4
    y = torch.zeros_like(x)
    z = torch.zeros(3,3,81,9)
    q = torch.zeros(3,3,2,81,9)
    assert np.isclose(objective((z,q),y,x==1).item(),np.log(9))
    z[:,:,0,0] = 9999
    assert np.isclose(objective((z,q),y,x==1).item(),np.log(9))
    out = grids(z[:,0],x)
    assert (out[:,0]==4).all() and (out[:,1:]==2).all()
    z[:,-1,1:,0] = 9999
    assert np.isclose(objective((z,q),y,x==1).item(),(1-.8*.6)*np.log(9))


def test_opportunity():
    assert np.allclose([learning_rate(e,1) for e in (1,16,24)],[.002,.0003,.00005])
    assert not longer([dict(ce=1.)]*16)
    assert longer([dict(ce=1.)]*12+[dict(ce=.98)]*4)
