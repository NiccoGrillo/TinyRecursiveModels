"""Synthetic tensors only. No cluster files, training jobs or puzzles."""
from contextlib import nullcontext
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from experiments.answer_revision import revision as r
from experiments.reader_challenge import challengers


def load(monkeypatch):
    spec = importlib.util.spec_from_file_location("_revision_runner",Path(__file__).with_name("revise.py"))
    m = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as patch:
        stub = SimpleNamespace
        modules = dict(revision=r,challengers=challengers,
                       feedback=stub(verify=None,strict=lambda x,y,g:(g==y[None,None]).all(-1)),
                       io_utils=stub(sources=None,start=None,digest=None,save_json=None),
                       pg_cache=stub(load_bank=None,signature=None,RANGES=None))
        for key,value in modules.items():
            patch.setitem(sys.modules,key,value)
        spec.loader.exec_module(m)
    monkeypatch.setattr(torch,"autocast",lambda *_args,**_kw:nullcontext())
    return m


def fixture():
    torch.manual_seed(2027)
    x = torch.randint(0,6,(3,36))
    grid = torch.randint(0,6,(3,4,36)).byte()
    p = torch.randn(3,4,36,3,6).softmax(-1).half()
    order = torch.rand(3,4).argsort(1)
    target = torch.randint(0,6,(3,4,36)).byte()
    return r.Revision((6,6),width=32),(x,grid,p,order),target


def test_target_is_coherent_and_peer_independent():
    ref = torch.tensor([[2,2,2]])
    grid = torch.tensor([[[0,0,0],[1,1,1],[1,0,0],[0,1,1]]],dtype=torch.uint8)
    sister = grid.clone()
    sister[0,1] = torch.tensor([0,0,1])
    good = torch.tensor([[False,True,False,False]])
    target = r.target(grid,ref,good,sister,good)
    assert torch.equal(target[0,0],sister[0,1]) and torch.equal(target[0,1],grid[0,1])
    assert (r.target(grid,ref,~good & False,sister,~good & False) == 2).all()


@pytest.mark.parametrize("arm",r.ARMS)
def test_candidate_and_dense_gradients(monkeypatch,arm):
    m = load(monkeypatch)
    net,obs,y = fixture()
    x,g,p,order = obs
    mask = torch.zeros_like(order,dtype=torch.bool)
    batch = obs,y,mask
    assert m.parity(net,batch)["unlinked"] > 0
    result = net(*obs,arm)
    assert result.grid.shape == g.shape and result.grid.dtype == torch.uint8
    assert not (result.alternative == result.anchor).any()
    for stage in result.stages:
        keep = stage.logp.exp().gather(-1,result.anchor.long()[...,None]).squeeze(-1)
        torch.testing.assert_close(keep,1-stage.edit.sigmoid())
        pref = stage.logp.exp().gather(-1,result.alternative.long()[...,None]).squeeze(-1)
        torch.testing.assert_close(pref,stage.edit.sigmoid()*stage.pointer.sigmoid())
    stats = m.update(net,arm,batch)
    assert torch.isfinite(stats).all() and stats[-1] > 0
    for w in (net.head[-1].weight,net.global_block.qkv[1].weight,
              net.embed.weight,net.history[0].weight,net.local[0].weight):
        assert torch.isfinite(w.grad).all() and w.grad.norm() > 0
    assert (net.head[-1].weight.grad.norm(dim=1)>0).all()
    # Cyclic reordering simply permutes the same four predictions.
    shifted = net(x,g,p,order.roll(1,1),arm)
    torch.testing.assert_close(result.stages[-1].logp.roll(1,1),shifted.stages[-1].logp)


def test_private_fallback_and_identical_anchors():
    net,obs,_ = fixture()
    x,g,p,order = obs
    out = net(*obs,"private")
    own = r.gather(p,order).float().amax(-2)
    own.scatter_(-1,out.anchor.long()[...,None],-torch.inf)
    assert torch.equal(own.argmax(-1).byte(),out.alternative)
    forced = net(*obs,"paired",drop=torch.ones_like(order,dtype=torch.bool))
    assert torch.equal(forced.stages[-1].logp,out.stages[-1].logp)
    loss,_ = r.objective(out,out.anchor)
    assert torch.isfinite(loss) and loss > 0
    with pytest.raises(ValueError):
        net(*obs,"private",mode="displace")


def test_split_rotation_and_label_alignment(monkeypatch):
    m = load(monkeypatch)
    valid = torch.tensor([[False]*4,[True]*4,[True,False,True,False]]*10)
    groups,hold = r.subsets(valid,reserved=9,n=3)
    assert hold.max() < 9
    for t,ix,order,mask,g in r.plan(groups,17,50):
        assert ix.min() >= 9 and not valid[ix[:4]].any() and valid[ix[4:6]].sum()==4
        assert torch.equal(order.sort(1).values,torch.arange(4)[None].expand_as(order))
    a = torch.arange(900)[None,None].expand(2,4,900)
    prob = a[...,None,None].expand(2,4,900,3,6)
    for g in range(8):
        assert torch.equal(m.orient(a,g),m.orient(prob,g,-3)[...,1,2])
    with pytest.raises(ValueError,match="reserved"):
        m.training_batch({},hold,order,mask,0)


def test_development_events(monkeypatch):
    m = load(monkeypatch)
    net,obs,_ = fixture()
    x,g,p,order = obs
    reader = challengers.Challenger("no_energy",shape=(6,6))
    out = net(*obs,"paired")
    y = out.grid[:,0].clone()
    original = (g == y[:,None]).all(-1)
    counts = dict(zip(m.EVENTS,m.events(x,y,g,original,order,out,reader).tolist(),strict=True))
    assert counts["layouts"] == counts["available"] == len(x)
    assert counts["added"] == counts["source_empty"]
    assert counts["changed_cells"] == counts["unsupported_cells"]+counts["copied_peer_cells"]
    assert counts["repaired_workers"] == sum(counts[k] for k in (
        "single_copy_repairs","multi_copy_repairs","novel_repairs"))
