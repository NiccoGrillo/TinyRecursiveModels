"""Regression checks for signed hidden edits and eligibility at the fork."""
import numpy as np
import torch

from experiments.anchor_revision.trm_actions import describe, make_edit, scores
from experiments.decision_stability.model import State


def test_signed_edit_and_null_preserve_the_immediate_answer():
    rng=np.random.default_rng(173)
    weight=rng.normal(size=(6,24))
    state=State(torch.tensor(rng.normal(size=(3,6,24)),dtype=torch.float32),torch.zeros(3,6,24))
    z=np.einsum("bnh,kh->bnk",state.z_H[:,1:].numpy(),weight)
    pos=np.array([0,1,2])
    active=np.array([True,False,True])
    noise=rng.normal(size=(3,24))
    norms=[]
    for direction,fraction in (("dampen",.25),("null",1.),("strengthen",1.75)):
        new,norm,m,applied=make_edit(state,z,pos,active,direction,weight,1,noise)
        assert new.z_L is state.z_L
        assert not np.shares_memory(new.z_H.numpy(),state.z_H.numpy())
        delta=(new.z_H-state.z_H).numpy()
        assert np.array_equal(np.any(delta!=0,axis=-1).sum(1),active.astype(int))
        dz=np.einsum("bnh,kh->bnk",delta[:,1:],weight)
        changed=z+dz
        assert np.array_equal(changed.argmax(-1),z.argmax(-1))
        sample=np.arange(len(pos))
        top=np.argsort(-z[sample,pos],axis=-1)[:,:2]
        margin=changed[sample,pos,top[:,0]]-changed[sample,pos,top[:,1]]
        np.testing.assert_allclose(margin[active],fraction*m[active],atol=2e-6)
        if direction=="null":
            assert np.abs(dz).max()<2e-6
        norms.append(norm)
    np.testing.assert_allclose(norms[0],norms[1],atol=2e-6)
    np.testing.assert_allclose(norms[0],norms[2],atol=2e-6)


def test_source_probability_and_eligibility():
    z=np.zeros((1,5,4,11))
    z[...,3]=5.
    z[0,-3,1,4]=10.
    z[0,:,2,0]=15.
    x=np.array([[1,1,1,6]])
    valid,feat,pred,p,soft=describe(z,x)
    assert valid.tolist()==[[True,False,False,False]]
    assert np.isfinite(feat).all()
    native,exp=scores(z)
    np.testing.assert_allclose(native.sum(-1),1.,atol=2e-6)
    np.testing.assert_allclose(exp.sum(-1),1.,atol=2e-6)
    assert np.array_equal(native.argmax(-1), exp.argmax(-1))
    assert soft[0,0]>p[0,0]
