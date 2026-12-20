"""Synthetic tests only. No pretrained parameters, GPU or puzzle data."""
from contextlib import nullcontext
import importlib.util
import itertools
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from experiments.answer_archive import budget, reader
from experiments.conditional_paths.proposal import replay_value
from experiments.paired_generation import pg_model
from experiments.recovery_generator import prior


def load(monkeypatch):
    spec = importlib.util.spec_from_file_location("_recovery_synthetic",Path(__file__).with_name("recovery.py"))
    runner = importlib.util.module_from_spec(spec)
    stub = SimpleNamespace
    with monkeypatch.context() as patch:
        modules = dict(backbone=stub(step=lambda base,z,x:.98*z+.05*x+.05*torch.randn_like(z),
            fresh=lambda base,x:torch.randn_like(x),energy=lambda base,z,x:z.mean((1,2))),
            budget=budget, feedback=stub(verify=None,strict=lambda x,y,g:(g==y[None,None]).all(-1)),
            io_utils=stub(sources=None,save_json=None,start=None,digest=None),
            pg_cache=stub(embeddings=lambda base,x,k:base.embed[x].repeat(k,1,1),
                         load_bank=None,signature=None,key=None,source_bank=None,RANGES=None),
            pg_model=pg_model,pg_rollout=stub(models=None,READERS={}),prior=prior,
            proposal=stub(replay_value=replay_value),
            **{"models.losses":stub(log_stablemax=lambda s,d:s.log_softmax(d))})
        for key,val in modules.items():
            patch.setitem(sys.modules,key,val)
        spec.loader.exec_module(runner)
    monkeypatch.setattr(torch.cuda,"manual_seed",torch.random.default_generator.manual_seed)
    monkeypatch.setattr(torch,"autocast",lambda *_args,**_kwargs:nullcontext())
    return runner


def fixture(monkeypatch):
    runner = load(monkeypatch)
    torch.manual_seed(1276)
    b,k,l,d,v = 3,4,36,32,6
    base = torch.nn.Module()
    base.embed = torch.randn(v,d)
    base.decode = lambda z:z[...,:v]
    r = reader.Reader("private",shape=(6,6))
    with torch.no_grad():
        r.confidence[-1].weight.normal_()
    net = prior.Prior(d,v,(6,6))
    x = torch.randint(0,v,(b,l))
    bank = dict(x=x,y=torch.randint(0,v,x.shape),
        p=torch.randn(b,k,l,3,v).softmax(-1).half(),grid=torch.randint(0,v,(b,k,l)).byte(),
        energy=torch.randn(b,k),valid=torch.zeros(b,k,dtype=torch.bool))
    return runner,base,r,net,bank


def test_exhaustive_credit_and_duplicate_removal():
    torch.manual_seed(64)
    g = torch.randint(0,5,(2,16,5))
    g[:,4] = g[:,8] = g[:,14] = g[:,1]
    e,s = torch.zeros(2,16), torch.randn(2,16)
    e[:,8] = -1.
    h = g[...,0] > 1
    a = prior.assignments(4,g.device)
    utility, chosen, available, winner = prior.portfolios(g,e,s,h,a)
    assert a.tolist() == [list(v) for v in itertools.product(range(3),repeat=4)]
    for j,u in enumerate(a):
        i = torch.cat((torch.arange(4),4+4*u+torch.arange(4)))
        keep = reader.representatives(g[:,i],e[:,i])
        correct = s[:,i].masked_fill(~keep,-torch.inf).argmax(1)
        assert torch.equal(winner[:,j],correct)
        assert torch.equal(chosen[:,j],h[:,i].gather(1,correct[:,None]).squeeze(1))
        assert torch.equal(available[:,j],h[:,i].any(1))
    assert utility.shape == (2,81)


def test_exact_policy_gradient_and_action_indifference():
    z = torch.zeros(2,4,3,requires_grad=True)
    a = prior.assignments(4,z.device)
    reward = (a[None,:,0] == 2).float().expand(2,-1)
    loss,_ = prior.policy(z,reward,a)
    assert float(loss.detach()) == pytest.approx(-1./3)
    loss.backward()
    assert (z.grad[:,0,2] < 0).all() and (z.grad[:,0,:2]>0).all()
    assert z.grad[:,1:].abs().max() < 1e-7
    assert prior.policy(z,torch.ones_like(reward),a)[0] == 0


def test_identity_and_local_support():
    p = torch.randn(8,900)
    mask = prior.sparse_strength(p,torch.randn_like(p))
    assert (mask.gt(0).sum(-1) <= 72).all() and mask.max() < 1.5
    assert not prior.sparse_strength(torch.zeros_like(p),p).any()


def test_reserved_layouts_never_sampled():
    v = torch.tensor([[False,False],[True,True],[True,False]]*8)
    groups,ids = prior.subsets(v,reserved=9,n=3)
    assert int(ids.max()) < 9
    for _,ix in prior.plan(groups,17,50):
        assert int(ix.min()) >= 9 and not v[ix[:2]].any() and int(v[ix[2]].sum()) == 1
    with pytest.raises(ValueError):
        prior.subsets(v,reserved=9,n=4)


def test_full_early_intervention_and_one_action_deployment(monkeypatch):
    r,base,reader0,net,b = fixture(monkeypatch)
    start,op,out,c = r.exercise(base,reader0,net,b,714,"paired",False)
    audit = r.replay(base,reader0,net,b,714,start,op,out,c)
    assert audit["plans"] == 81 and audit["moved"] > 0
    assert audit["reverse"] == 0 and audit["left"] > 0
    none = r.finish(base,start,op.select(torch.zeros_like(start.edges[...,0])))
    assert torch.equal(none.grid,out[0].grid) and torch.equal(none.energy,out[0].energy)


@pytest.mark.parametrize("arm",prior.ARMS)
def test_end_to_end_derivatives(monkeypatch,arm):
    r,base,reader0,net,b = fixture(monkeypatch)
    stats,counts = r.update(base,reader0,net,b,715,arm)
    assert torch.isfinite(stats).all() and stats[6] > 0
    for g in (net.record[0].weight,net.query.weight,net.write.weight,net.router[-1].weight):
        assert g.grad.norm() > 0 and torch.isfinite(g.grad).all()
    stats = r.totals(counts)
    assert stats["identity"] + stats["action_a"] + stats["action_b"] == 12


def test_split_gradient_matches_single_graph(monkeypatch):
    r,base,reader0,net,b = fixture(monkeypatch)
    start,op,out,c = r.exercise(base,reader0,net,b,715,"paired",True)
    weights,expected = r.endpoint_weights(base,out,c.target)
    gradients = []
    direct = []
    for i in range(2):
        grad,_ = r.replay_gradient(base,start,op.fields[:,:,i],out[i+1].tape,c.target[:,i],
                                   weights[:,i],True)
        gradients.append(grad)
        z = start.z
        torch.cuda.manual_seed(start.draw+8)
        x = r.condition(start.x,op.fields[:,:,i])
        for t in range(7,43):
            z = r.step(base,z,x if t <= 18 else start.x)
        assert torch.equal(z,out[i+1].tape[-1])
        direct.append(r.nll(r.logits(base,z),c.target[:,i]))
    costs = torch.cat(direct,1)
    soft = 4.*(torch.log(costs.new_tensor(8))-torch.logsumexp(-costs/4.,1))
    full = (.25*costs.mean(1)+.75*soft).mean()/b["x"].shape[1]
    torch.testing.assert_close(full, expected)
    g, = torch.autograd.grad(full,op.fields)
    torch.testing.assert_close(g, torch.stack(gradients,2), rtol=2.e-5,atol=1.e-7)
