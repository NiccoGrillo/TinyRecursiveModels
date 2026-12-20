"""Tensor-only CPU tests. No solver, weights or puzzle files are required."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from experiments.conditional_paths.proposal import replay_value
from experiments.paired_generation import pg_model as m


def tensors(dtype=torch.float32):
    torch.manual_seed(1897)
    b, k, l, d, v = 2, 4, 20, 32, 6
    own = torch.randn(b, l, d).to(dtype)
    z = torch.randn(b, k, l, d).to(dtype)
    p = torch.randn(b, k, l, 3, v).softmax(-1).half()
    edges = m.cycle(torch.tensor([[0, 3, 2, 1], [1, 2, 3, 0]]))
    roles = torch.randn(b, k, m.ROLES)
    return m.Generator(d, v, (4, 5)), (own, z, p, edges, roles)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_symmetric_matched_perturbations(dtype):
    net, args = tensors(dtype)
    p = net(*args, "paired")
    assert torch.equal(p.z, net(*args, "paired", mode="reverse").z)
    assert torch.equal(net(*args, "paired", mode="left").z, net(*args, "single").z)
    assert torch.equal(net(*args, "paired", mode="none").z, net(*args, "none").z)
    for mode in ("left", "right", "none", "displace"):
        out = net(*args, "paired", mode=mode)
        assert not torch.equal(out.z, p.z)
        d = (out.z.float()-args[1].float()).square().mean((-1,-2)).sqrt()
        torch.testing.assert_close(d, torch.full_like(d, m.RADIUS), atol=.003, rtol=0.)
    if dtype == torch.float32:
        dot = ((p.z-args[1])*args[1]).mean(-1)
        assert dot.abs().max().item() < 1e-5


def test_drop_and_single_source_information_barriers():
    net, args = tensors()
    p, e = args[2], args[3]
    original = net(*args, "paired").z
    assert (e[...,0] != e[...,1]).all()
    for i in range(2):
        assert torch.equal(e[...,i].sort(-1).values, torch.arange(4).expand(2,-1))
    # Only the two edges containing donor zero may change on puzzle zero.
    p[0,0] = p[0,0].roll(1,-1)
    after = net(*args, "paired").z
    changed = (after != original).any(-1).any(-1)
    assert torch.equal(changed[0], (e[0] == 0).any(-1)) and not changed[1].any()
    for u, mode in ((.05,"none"), (.15,"right"), (.25,"left"), (.75,"both")):
        a = net(*args, "paired", dropout=torch.full((2,4), u))
        assert torch.equal(a.z, net(*args, "paired", mode=mode).z)


def test_population_width_and_position_gradients():
    net, args = tensors()
    x, z, p, e, r = args
    p = p.float().requires_grad_()
    out = net(x, z, p, e, r, "paired", draw=torch.full((2,4), .5))
    probe = (out.z[0, 0]*torch.randn_like(out.z[0,0])).sum()
    probe.backward()
    assert torch.equal(p.grad[0].flatten(1).abs().sum(1)>0, torch.tensor([1,0,0,1]).bool())
    assert not p.grad[1].any()
    assert net.write.weight.grad.norm() > 0
    small = net(x, z[:,:2], p, e[:,:2], r[:,:2], "paired", draw=torch.full((2,2), .5))
    torch.testing.assert_close(out.z[:,:2], small.z)


def test_utility_sign_and_independent_baselines():
    assert torch.equal(m.switches(2, "cpu"), torch.tensor(
        [[True,True],[False,True],[True,False],[False,False]]))
    logits = torch.zeros(1,2,m.ACTIONS, requires_grad=True)
    utility = torch.tensor([[.5, 0., 1., 1.]], requires_grad=True)
    loss, credit = m.policy_loss(logits, torch.tensor([[0,1]]), utility)
    assert credit.tolist() == [[.5,-.5]]
    loss.backward()
    assert logits.grad[0,0,0] < 0 and logits.grad[0,1,1] > 0
    assert utility.grad is None


def test_training_draws_and_ramp():
    val = torch.tensor([[0,0],[1,1],[1,0],[0,0],[0,1]]).bool()
    a = list(m.plan(val, 17, 200))
    b = list(m.plan(val, 17, 200))
    for (s, i), (t, j) in zip(a, b, strict=True):
        assert s == t and torch.equal(i, j) and not val[i[:2]].any()
        assert int(val[i[2]].sum()) == 1 and len(i) == m.BATCH
    assert m.rate(m.WARM) == m.PEAK
    assert m.rate(m.STEPS) == pytest.approx(.1*m.PEAK)


def tiny_module(monkeypatch):
    """Load the flat runner in isolation, using an analytic linear recurrence."""
    spec = importlib.util.spec_from_file_location(
        "_paired_fixture", Path(__file__).with_name("pg_rollout.py"))
    runner = importlib.util.module_from_spec(spec)
    stub = SimpleNamespace
    with monkeypatch.context() as patch:
        modules = dict(backbone=stub(energy=lambda base,z,x:z.float().mean((1,2)),
            fresh=lambda base,x:torch.randn_like(x), checked=None,
            step=lambda base,z,x,eps:.985*z+.01*x+.03*eps),
            branches=stub(load_base=None,prime=None), budget=stub(visible=None),
            feedback=stub(verify=None,strict=lambda x,y,g:(g==y[None,None]).all(-1)),
            history=stub(model_for=None), io_utils=stub(digest=None,save_json=None,sources=None),
            pg_cache=stub(DEPTH=42,SOURCES=4,RANGES=None,signature=None,load_bank=None,
                embeddings=lambda base,x,k:x.repeat(k,1,1),source_bank=None,key=None),
            pg_model=m,proposal=stub(replay_value=replay_value),
            **{"models.losses":stub(log_stablemax=lambda s,d:s.log_softmax(d))})
        for key, value in modules.items():
            patch.setitem(sys.modules, key, value)
        spec.loader.exec_module(runner)
    return runner


def test_grading_and_exact_paired_replay(monkeypatch):
    r = tiny_module(monkeypatch)
    monkeypatch.setattr(torch.cuda, "manual_seed", torch.random.default_generator.manual_seed)
    r.pick = lambda reader,x,g,e:e.argmin(1)
    net, (x, _, p, _, _) = tensors()
    base = SimpleNamespace(decode=lambda z:z[...,:6], training=True)
    call = (base, net, x, p, 721, "paired")
    out = r.generate(*call, paired=True, sample=True)
    with torch.no_grad():
        replay = r.generate(*call, sample=True)
        twin = r.generate(*call, mode="off")
    assert torch.equal(out.g0, twin.g) and torch.equal(out.e0, twin.e)
    assert torch.equal(out.g, replay.g) and torch.equal(out.e, replay.e)
    bank = dict(x=x, y=out.g[:,0].long(), energy=out.e0,
                valid=torch.zeros_like(out.e0).bool(), grid=out.g0)
    hit, ordinary, utility, events = r.grade(None, bank, out)
    assert hit[:,0].all() and events[0] == 2 and utility.shape == (2,6)
    loss, stats = r.objective(bank, out, hit, ordinary, utility)
    loss.backward()
    assert torch.isfinite(stats).all() and net.fields.weight.grad.norm() > 0
    assert net.route.weight.grad.norm() > 0
