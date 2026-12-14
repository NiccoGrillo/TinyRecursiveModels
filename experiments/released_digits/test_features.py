"""Check information controls on synthetic arrays without instantiating a network."""
import pytest
import torch
from .chooser import encode,ACTIONS


def test_feature_paths():
    h = torch.rand(3,5,81,9)
    obs = dict(hist=h,sites=torch.arange(12).reshape(3,4),oldsite=torch.arange(3),
               blank=torch.ones(3,81),symbols=torch.arange(8).view(1,4,2).repeat(3,1,1),
               stage=torch.ones(3))
    v = encode(obs,"joint")
    assert v.shape==(3,2,89,70)
    alt = dict(obs,hist=h[:,[0,1,2,4,3]])
    assert torch.equal(v.flip(1),encode(alt,"joint"))
    edited = h.clone()
    edited[:,4,2] += .2
    new = dict(obs,hist=edited)
    for k in ("parent","leader"):
        assert torch.equal(encode(obs,k),encode(new,k))
    assert not torch.equal(v,encode(new,"joint"))
    assert torch.equal(encode(obs,"add")[:,0],encode(new,"add")[:,0])
    edited = h.clone()
    edited[:,3:,2] = h[:,[4,3],2]
    assert torch.equal(encode(obs,"unordered"),encode(dict(obs,hist=edited),"unordered"))
    assert len(ACTIONS)==16 and ACTIONS[5]==[(0,3),(1,2)]
    with pytest.raises(AssertionError):
        encode(dict(obs,truth=torch.ones(3)),"joint")
