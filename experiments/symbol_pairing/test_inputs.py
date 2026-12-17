"""Synthetic data transforms only. Networks run on Isambard."""
import pytest
import torch
from .model import (ARMS, KEYS, cheap, coverage_labels, field_labels, losses,
                    masks, marginal, products, transform, trial_margins)


def fixture():
    gen = torch.Generator().manual_seed(15127)
    h = torch.rand(3,5,81,9,generator=gen)
    s = torch.arange(4).expand(3,4)
    d = torch.tensor([[[2,6],[1,8],[0,2],[5,4]]]).expand(3,-1,-1)
    obs = dict(hist=h,sites=s,symbols=d,blank=torch.ones(3,81,dtype=torch.bool),
               oldsite=torch.tensor([4,3,7]),stage=torch.tensor([2,1,3]))
    return obs,*masks(s,gen)


def test_input_path_and_isolation():
    obs,perm,swap = fixture()
    assert set(obs)==set(KEYS)
    def x(obs,arm):
        return transform(obs,arm,perm,swap)
    with pytest.raises(AssertionError):
        x(dict(obs,answer=torch.zeros(3,81)),"joint")
    base = x(obs,"joint")
    assert base.shape==(3,2,9,81,16)
    reversed_obs = dict(obs,hist=obs["hist"][:,[0,1,2,4,3]])
    for arm in set(ARMS)-{"first","second"}:
        assert torch.equal(x(reversed_obs,arm),x(obs,arm).flip(1))
    alt = obs["hist"].clone()
    alt[:,4] *= .3
    for arm in ("parent","first"):
        assert torch.equal(x(obs,arm),x(dict(obs,hist=alt),arm))
    assert torch.equal(x(obs,"add")[:,0],x(dict(obs,hist=alt),"add")[:,0])
    assert not torch.equal(base,x(dict(obs,hist=alt),"joint"))
    assert torch.equal(base[:,:,:,:4],x(obs,"local")[:,:,:,:4])
    assert not torch.equal(base,x(obs,"local"))


def test_local_target_permutation():
    obs,perm,swap = fixture()
    y = torch.arange(81).expand(3,-1)%9
    z = field_labels(y,perm,"local")
    assert torch.equal(y,perm.gather(-1,z.unsqueeze(-1)).squeeze(-1))
    assert torch.equal(z[:,:4],y[:,:4])
    assert torch.equal(transform(obs,"local",perm,swap)[:,0,:,:,2].transpose(1,2).gather(2,z[:,:,None]),
                       obs["hist"][:,2].gather(2,y[:,:,None]))


def test_signs_and_mixture():
    obs,_,_ = fixture()
    d = obs["symbols"]
    truth = torch.tensor([[2,1,2,8]]).expand(3,-1)
    label = coverage_labels(d,truth)
    assert label[0].tolist()==[1,-1,0,-1,0,0]
    h = trial_margins(obs)
    assert torch.equal(h[:,:,0],obs["hist"][:,:,0,2]-obs["hist"][:,:,0,6])
    ref = cheap(obs)
    assert ref["equality"][0].tolist()==[0,1,0,0,0,0]
    assert torch.allclose(ref["mixture"],ref["means"]+.25*ref["trial_sign"],atol=1.e-6)
    x = torch.zeros(3,2,81,9)
    x[:,:,0,2] = 4
    x[:,:,1,1] = torch.tensor([2.,-3.])
    m,t = marginal(x,obs["sites"],d)
    assert torch.equal(m,products(torch.tensor([[4.,-.5,0.,0.]]).expand(3,-1)))
    assert t.shape==(3,6)


def test_objective_handles_no_coverage():
    obs,_,_ = fixture()
    truth = torch.zeros(3,6)
    targets = (truth,torch.ones(3,81,dtype=torch.long),obs["blank"],obs["sites"])
    v = losses((torch.zeros(3,6,2),torch.zeros(3,2,81,9)),targets)
    assert torch.allclose(v,torch.tensor([1.,2.,9.,9.]).log())
