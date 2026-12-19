"""Synthetic transformation and budget checks. No learned forward passes."""
import numpy as np
import torch

from .model import features,route,masks,objective,weights,ARMS,FEATURES
from .train import jobs, SEEDS, bits
from .common import B


def sample(n=12):
    gen = torch.Generator().manual_seed(307)
    def mass(*shape):
        return torch.randn(*shape,81,9,generator=gen).softmax(-1)
    x = torch.ones(n,81,dtype=torch.int)
    x[:,7::3] = 4
    edit = x[:,None].expand(-1,2,-1).clone()
    edit[:,:,:5] = 5
    edit[:,1,4] = 6
    return dict(x=x,h=mass(n,3),r=mass(n,2),z=mass(n).log(),q=mass(n),edit=edit)


def test_mask_before_read():
    d = sample()
    f = features(d,"paired")
    assert f.shape==(12,2,9,81,FEATURES)
    for k in ARMS:
        a = features(d,k,bits(12,101,"cpu"))
        assert a.shape==f.shape and torch.isfinite(a).all()
    for k,h in (("guesses",[0,1]),("proxy",[0,1]),("first",[1]),("second",[0])):
        r = d["r"].clone()
        r[:,h] = torch.nan
        assert torch.equal(features(d,k),features(dict(d,r=r),k))
    r = d["r"].clone()
    r[:,1] = torch.nan
    assert torch.equal(features(dict(d,r=r),"late")[:,0],f[:,0])
    assert not torch.equal(features(d,"proxy"),features(d,"guesses"))


def test_binding_and_negative_control():
    d = sample()
    f = features(d,"paired")
    crossed = features(d,"crossed")
    both = dict(d,edit=d["edit"].flip(1),r=d["r"].flip(1))
    assert torch.equal(features(both,"paired"),f.flip(1))
    assert not torch.equal(crossed,f)
    random = bits(12,18184,"cpu")
    assert torch.equal(features(d,"unbound",random),torch.where(random[:,None,None,None,None],crossed,f))
    for k in ("mean","range"):
        assert torch.equal(features(d,k),features(dict(d,r=d["r"].flip(1)),k))
    given,m,e = masks(d["x"],d["edit"])
    assert (e.sum((2,3))==1).all() and (m.sum((2,3))==5).all()
    assert not (given[:,None]*m).any()


def test_broadcast_example():
    d = sample(1)
    d["h"][:,1,4,3:5] = .5
    d["r"][0,:,4,3:5] = torch.tensor([[.9,.1],[.4,.6]])
    d["r"][0,:,12,6] = torch.tensor([.8,.2])
    for key,expected in (("paired",.18),("crossed",-.18)):
        f = features(d,key)[0,:,6,12]
        contrast = (f[0,25]-f[1,25])*(f[0,18]-f[1,18])
        assert abs(float(contrast)-expected)<1.e-6


def test_loss_weights():
    d = sample(5)
    w = weights(d["x"],d["edit"])
    assert torch.allclose(w.sum(1),torch.ones(5))
    assert not w[d["x"]!=1].any()
    assert (w[:,4]>w[:,1]).all() and (w[:,1]>w[:,6]).all()
    z = torch.zeros(5,2,81,9)
    loss = objective((z,z[:,:,None].expand(-1,-1,2,-1,-1)),torch.ones(5,81,dtype=torch.long),w)
    assert np.isclose(float(loss),np.log(9))


def test_balanced_assignments():
    tasks = [jobs(i) for i in range(5)]
    assert len(set(sum(tasks,[])))==30 and all(len(g)==6 for g in tasks)
    for g in tasks:
        for seed in SEEDS:
            assert sum(s==seed for _,s in g)==2
    assert B==1024
