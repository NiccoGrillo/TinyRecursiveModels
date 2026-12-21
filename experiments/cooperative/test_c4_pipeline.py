"""Synthetic CPU parity and gradients only. No optimizer or task examples."""
import json
from types import SimpleNamespace
import pytest
import torch

from . import c4_learn as learn, c4_panel as panel, c4_roll, credit
from .c4_model import Writer
from .test_rollout import fixture
from ..answer_archive.reader import Decision, representatives


def setup(monkeypatch):
    base,_,x,p = fixture(monkeypatch)
    base.requires_grad_(False)
    writer = Writer(16,6,(4,4))
    reader = learn.Policy(writer.worker_dim,writer.bank_dim)
    with torch.no_grad():
        reader.score[-1].weight.normal_(0,.4)
    def judge(x,g,e,clocks):
        score = (g==x[:,None]).float().sum(-1)
        return Decision(score,e,e,representatives(g,e))
    def strict(x,y,values):
        return values[...,0]==y[:,0]
    grids = torch.randint(0,6,(len(x),4,16),dtype=torch.uint8)
    batch = dict(x=x,y=x,p=p,grid=grids,valid=grids[...,0]==x[:,:1])
    return base,writer,judge,strict,batch,reader


def test_replay_pipeline(monkeypatch):
    base,writer,judge,strict,batch,router = setup(monkeypatch)
    d = panel.collect(base,writer,judge,strict,batch,508,router,audit=True)
    assert d["table"].shape==(2,2,6,6,6,6,2)
    assert d["worker"].shape==(2,2,4,6)
    assert d["action_off"].sum()==0
    assert (d["action_scrambled"]==d["action_router"]).eq(d["action_router"]<2).all()
    assert d["result_private"].shape==(2,2,6)
    for k in ("off","router","uniform","self","scrambled"):
        for i in range(2):
            act=d["action_"+k]
            ref=panel.select(d["table"][:,i],d["worker"][:,i],act)
            assert torch.equal(d["result_"+k][:,i],ref)
    summary = panel.describe(d)
    json.dumps(summary,allow_nan=False)
    assert summary["replay"]["layouts"]==2
    labels=learn.labels(d["table"],d["worker"],d["action_router"])
    assert labels.shape==(2,4,6,3) and not labels[:,:,1].any()
    assert torch.allclose(labels[...,2],(d["worker"].float()-d["worker"][:,:,:,1:2].float()).mean(1))
    router.calibrate(d["x"],d["a"])
    loss = (router.predict_all(d["x"].flatten(0,1),d["a"].flatten(0,1))-labels.flatten(0,1)).square().mean()
    loss.backward()
    assert router.score[-1].weight.grad.isfinite().all() and not d["a"].requires_grad
    with pytest.raises(RuntimeError):
        learn.fit(d["x"],d["a"],labels,torch.arange(2))


def test_gradient_and_native(monkeypatch):
    base,writer,judge,strict,batch,_=setup(monkeypatch)
    state=c4_roll.prefix(base,batch["x"],batch["p"],611)
    ids = learn.warm_actions(17,"cpu")[:2]
    field = writer(*state.args,ids)
    out=c4_roll.suffix(base,state,field)
    ok = panel.hits(strict,batch,out.grid)
    goal=credit.target(batch["y"],torch.cat((batch["grid"],out.grid),1),torch.cat((batch["valid"],ok),1))
    loss,_=learn.warm_loss(out,goal,ok,ids)
    loss.backward()
    assert writer.aligned.weight.grad.norm()>0 and writer.field.weight.grad.norm()>0
    assert all(p.grad is None for p in base.parameters())
    assert torch.equal(c4_roll.suffix(base,state,field.detach()).grid,out.grid)


def test_cohorts_and_schedule():
    ok = torch.zeros(49152,4,dtype=torch.bool)
    ok[1::3,0]=True
    ok[2::3]=True
    parts=learn.split(ok)
    assert len(parts["train"].unique())==2048 and parts["train"].min()>=8192
    assert not ok[parts["failed"]].any() and len(parts["failed"])==280
    assert ok[parts["mixed"]].sum()==280
    assert max(parts["mixed"].max(),parts["failed"].max())<8192
    assert torch.equal(parts["train"],learn.split(ok)["train"])
    assert learn.rate(200)==.0005
    with pytest.raises(ValueError):
        learn.rate(0)
