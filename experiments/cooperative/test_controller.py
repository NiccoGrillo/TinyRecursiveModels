"""Synthetic CPU controls. No EBR dependency or optimizer steps."""
import importlib.util
import math
from pathlib import Path
import sys

import pytest
import torch

from experiments.cooperative import controller as c
from experiments.conditional_paths import proposal


def setup_inputs(shape=(7,8),d=16,v=6,b=2):
    k,l = c.K,math.prod(shape)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1824)
        net = c.Controller(d,v,shape)
        x = torch.randn(b,l,d)
        lag,z = torch.randn(2,b,k,l,d)
        own,donors = torch.randn(2,b,k,l,3,v).softmax(-1)
        order = torch.rand(b,k).argsort(1)
        edges = torch.stack((order,order.roll(-1,1)),-1)
        roles = torch.randn(b,k,c.ROLES)
    return net, (x,lag,z,own,donors.half(),edges,roles)


@pytest.mark.parametrize("arm",c.ARMS)
def test_bounded_sparse_deterministic_fields_and_active_gradients(arm):
    net,data = setup_inputs()
    rng = torch.random.get_rng_state()
    x = data[0]
    out = net(*data,arm,0)
    assert out.shape == data[2].shape and out.dtype == torch.float32 and out.isfinite().all()
    assert torch.equal(out,net(*data,arm,0))
    assert not torch.equal(out,net(*data,arm,1))
    assert torch.equal(torch.random.get_rng_state(),rng)
    norm = out.square().mean(-1).sqrt()
    assert (norm <= 1.5*x.square().mean(-1).sqrt()[:,None]+1.e-6).all()
    count = (norm>0).sum(-1)
    assert ((count > 0) & (count <= math.ceil(.08*x.shape[1]))).all()
    probe = torch.linspace(-1,1,out.numel()).reshape_as(out)
    grad = torch.autograd.grad((probe*out).sum(),tuple(net.parameters()))
    for (name,_),g in zip(net.named_parameters(),grad,strict=True):
        assert g.isfinite().all() and g.abs().sum()>0, name


@torch.no_grad()
@pytest.mark.parametrize("arm",c.ARMS)
def test_donor_and_receiver_permutations_preserve_alignment(arm):
    model,(x,lag,z,own,donors,edges,roles) = setup_inputs()
    y = model(x,lag,z,own,donors,edges,roles,arm,1)
    order = torch.tensor([2,0,3,1])
    relabeled = model(x,lag,z,own,donors[:,order],order.argsort()[edges],roles,arm,1)
    torch.testing.assert_close(y,relabeled,atol=5.e-6,rtol=2.e-5)
    permuted = model(x,lag[:,order],z[:,order],own[:,order],donors,
                     edges[:,order],roles[:,order],arm,1)
    torch.testing.assert_close(permuted,y[:,order],atol=5.e-6,rtol=2.e-5)


def test_private_and_single_exclude_unaddressed_records():
    model,(x,lag,z,own,donors,edges,roles) = setup_inputs()
    # The first recipient can never read another recipient's state.
    own = own.requires_grad_()
    donors = donors.float().requires_grad_()
    for arm in c.ARMS:
        out = model(x,lag,z,own,donors,edges,roles,arm,0)
        local,foreign = torch.autograd.grad(out[0,0].square().sum(),(own,donors),allow_unused=True)
        assert local[0,0].abs().sum()>0
        assert not local[0,1:].any() and not local[1].any()
        if arm == "private":
            assert foreign is None
            changed = model(x,lag,z,own,torch.full_like(donors,float("nan")),edges,roles,arm,0)
            assert torch.equal(changed,out)
        else:
            assert not foreign[1].any()
            active = (foreign[0].abs().flatten(1).sum(1)>0).nonzero().flatten()
            expected = edges[0,0,:1] if arm=="single" else torch.arange(4)
            assert torch.equal(active,expected)


@torch.no_grad()
def test_equal_evidence_controls_and_marginal_invariance():
    model,(x,lag,z,own,donors,edges,roles) = setup_inputs()
    same = donors[:,:1].float().expand_as(own)
    fields = [model(x,lag,z,same,same,edges,roles,arm,0) for arm in c.ARMS]
    for out in fields[1:]:
        torch.testing.assert_close(out,fields[0])
    linked = model(x,lag,z,own,donors,edges,roles,"linked",1)
    swapped = model(x,lag,z,own,donors,edges,roles,"swap",1)
    assert not torch.allclose(swapped,linked)
    broken = c.swap_sources(donors,edges)
    torch.testing.assert_close(model(x,lag,z,own,broken,edges,roles,"linked",1),swapped)
    torch.testing.assert_close(model(x,lag,z,own,broken,edges,roles,"marginal",1),
                               model(x,lag,z,own,donors,edges,roles,"marginal",1))


def test_swap_keeps_whole_local_triples_and_moves_only_attempts():
    _,(_,_,_,_,donors,edges,_) = setup_inputs()
    records = torch.arange(donors.numel()).reshape(donors.shape)
    swapped = c.swap_sources(records,edges)
    equal = (records[:,:,None] == swapped[:,None,:]).all(-1).all(-1)
    assert equal.sum(1).eq(1).all() and equal.sum(2).eq(1).all()
    assert equal.any(-1).all()  # Each source visits every address in this fixture.
    assert torch.equal(swapped,c.swap_sources(records,edges))


@torch.no_grad()
def test_attention_can_reverse_donor_preference_and_abstain():
    model,(_,_,_,own,donors,edges,_) = setup_inputs()
    worker = torch.ones(2,4,56,96)
    source = torch.zeros(2,4,56,48)
    source[...,0] = torch.tensor([-1.,0.,1.,.5])[None,:,None]
    _,address = c.evidence(own,donors,edges,"linked")
    for layer in (model.key,model.query):
        layer.weight.zero_()
        layer.bias.zero_()
    model.key.weight[0,0] = 4.
    model.query.weight[0,0] = 4.
    _,positive = model.retrieve(worker,source,address)
    _,negative = model.retrieve(-worker,source,address)
    assert positive.argmax(2).eq(2).all() and negative.argmax(2).eq(0).all()
    _,private_ids = c.evidence(own,donors,edges,"private")
    _,private = model.retrieve(worker,source,private_ids)
    # Duplicated records do not force the evidence pathway to be constant.
    assert private[:,0].sum(1).max() < .05 and private[:,2].sum(1).min() > .95


def test_flat_import_and_bad_protocol(monkeypatch):
    monkeypatch.setitem(sys.modules,"proposal",proposal)
    spec = importlib.util.spec_from_file_location("controller",Path(c.__file__))
    flat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(flat)
    model,inputs = setup_inputs()
    mirror = flat.Controller(16,6,(7,8))
    mirror.load_state_dict(model.state_dict(),strict=True)
    assert torch.equal(mirror(*inputs,"linked",0),model(*inputs,"linked",0))
    with pytest.raises(ValueError):
        model(*inputs,"other",0)
    with pytest.raises(ValueError):
        model(*inputs,"private",2)
    with pytest.raises(ValueError):
        model(*inputs[:-1],inputs[-1][:,:,:3],"linked",1)
