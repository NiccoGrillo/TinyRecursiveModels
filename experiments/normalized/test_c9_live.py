"""C9 live and counterfactual checks on synthetic CPU inputs only."""
import numpy as np
import pytest
import torch

from . import c9_live as c
from .test_mix_eval import Ops, example


def schedule(seed):
    roles = {f"split{seed}": dict(a=Ops(0), b=Ops(1)), "tied17": dict(a=Ops(5))}
    return c.schedule(seed, roles, {17:Ops(2), 53:Ops(3), 107:Ops(4)})


@pytest.mark.parametrize("seed,base,right,left", [(17,2,3,4), (53,3,4,2), (107,4,2,3)])
def test_role_order_native_controls_and_streams(seed, base, right, left):
    pairs = schedule(seed)
    expected = dict(aa=(0,0), ab=(0,1), ba=(1,0), bb=(1,1), original=(base,base),
                    next=(base,right), previous=(base,left))
    if seed == 17:
        expected["tied"] = (5,5)
    assert tuple(pairs) == tuple(expected)
    assert {k:(a.shift,b.shift) for k,(a,b) in pairs.items()} == expected
    for r in range(3):
        assert c.draw(seed,r,7) == 86000700 + 100000*seed + r*100000000
    for s,r,b in ((12,0,0),(seed,-1,0),(seed,3,0),(seed,True,0),(float(seed),0,0),(seed,0,-1)):
        with pytest.raises(ValueError):
            c.draw(s,r,b)


@pytest.mark.parametrize("seed", [17,53])
def test_live_rotation_replay_and_accounting(seed, monkeypatch):
    pairs = schedule(seed)
    keys = list(pairs)
    lookup = {pair:k for k,pair in pairs.items()}
    calls = []
    worker = c.mix.live
    def track(ops,anchor,donors,reader,x,stream,name):
        calls.append((lookup[anchor,donors[0]],stream))
        return worker(ops,anchor,donors,reader,x,stream,name)
    monkeypatch.setattr(c.mix, "live", track)
    x,model = example(c.BATCH+2)
    data,t = c.deploy(Ops(0),pairs,model.reader,x,seed,2)
    g,idx = c.validate(data,seed,2)
    assert g.shape == (len(x),len(keys),8,12) and idx.shape == (len(x),len(keys),3)
    assert data["selectors"].tolist() == ["local","vote","energy"]
    first = c.draw(seed,2,0)
    assert calls == [(k,first) for k in keys]*2 + [(k,first+100) for k in keys[1:]+keys[:1]]
    for pair in pairs.values():
        for role in pair:
            uses = sum(p.count(role) for p in pairs.values())
            assert role.work == 3*uses*c.BATCH*4*42
    assert t["padded"] == 14 and t["batch"] == 16 and t["repeat"] == 2
    assert (t["logical_depth"],t["serial_depth"],t["per_policy_steps"]) == (42,84,336)
    assert t["executed_per_live_policy"] == 2*c.BATCH*336
    assert all(t["probes"].values()) and t["probes"]["role_halves"]
    for k in keys:
        live = t["live"][k]
        assert live["layouts"] == len(x) and live["batches"] == 2
        ms = live["ms_per_layout"]
        assert ms["total"] == pytest.approx(ms["first"]+ms["second"]+ms["reader"])
    snapshot = {k:v.copy() for k,v in data.items()}
    picks,replay = c.intervene(model.reader,x,data)
    assert np.array_equal(replay,idx[...,0]) and np.array_equal(picks[...,0],replay)
    assert all(np.array_equal(v,snapshot[k]) for k,v in data.items())


def test_archive_rejects_misaligned_halves_stale_choices_and_bad_metadata():
    x,model = example(3)
    src,_ = c.deploy(Ops(0),schedule(17),model.reader,x,17,0)
    c.validate(src,17,0)
    for field in ("grids","energy"):
        for p,k in ((1,0),(1,7),(2,0),(2,7),(5,0),(6,3)):
            data = {**src,field:src[field].copy()}
            data[field][0,p,k] = (data[field][0,p,k]+1)%6
            with pytest.raises(ValueError,match="role half" if p<4 else "original half"):
                c.validate(data,17,0)
    for i in range(3):
        data = dict(src,choices=src["choices"].copy())
        data["choices"][0,0,i] ^= 1
        with pytest.raises(ValueError,match="nominations"):
            c.validate(data,17,0)
    for key,bad in (("draws",src["draws"]+100), ("keep",~src["keep"]),
                    ("selectors",src["selectors"][::-1]), ("policies",src["policies"][::-1]),
                    ("score",np.full_like(src["score"],np.nan)), ("labels",np.empty(0)),
                    ("energy",src["energy"].astype(np.float64))):
        with pytest.raises(ValueError):
            c.validate({**src,key:bad},17,0)


def test_alignment_is_per_layout_and_preserves_relative_cost_within_half():
    e = torch.tensor([[2.,4,5,9,10,10,10,10], [600.,600,600,600,700,600,550,550]])
    expected = e.clone()
    expected[0,:4] += 2.5
    expected[0,4:] -= 2.5
    torch.testing.assert_close(c.align(e),expected)
    torch.testing.assert_close(c.align(expected),expected)


def test_intervention_reselects_duplicate_representatives_only_on_target_panels():
    # Identical grids. Raw energy favors slot 4. Constant costs tie at slot 0.
    # Slot 1 is the furthest below its half mean and wins after alignment.
    x,model = example(2)
    keys = c.names(17)
    shape = (len(x),len(keys),8)
    bank = dict(grids=np.ones((*shape,12),np.uint8), policies=np.array(keys),
                energy=np.broadcast_to(np.array([516,511,517,518,301,302,303,304],np.float32),shape),
                choices=np.full((*shape[:2],3),4,np.uint8))
    picks,replay = c.intervene(model.reader,x,bank)
    assert (replay == 4).all() and (picks[...,0] == 4).all()
    assert (picks[...,1] == 0).all()
    for i,k in enumerate(keys):
        expected = 1 if k in ("ab","ba","next","previous") else 4
        assert (picks[:,i,2] == expected).all()


def test_deploy_rejects_training_or_nondeterministic_replay(monkeypatch):
    x,model = example(2)
    pairs = schedule(17)
    for bad_x in (x.float(), x[:0], x[0]):
        with pytest.raises(ValueError,match="deployment"):
            c.deploy(Ops(0),pairs,model.reader,bad_x,17,0)
    with pytest.raises(ValueError,match="deployment"):
        c.deploy(Ops(0),pairs,model.reader.train(),x,17,0)
    worker = c.mix.live
    def bad(*args):
        row,cost = worker(*args)
        row["score"][0,0] += len(trace)
        trace.append(1)
        return row,cost
    trace = []
    monkeypatch.setattr(c.mix,"live",bad)
    with pytest.raises(ValueError,match="warm replay"):
        c.deploy(Ops(0),pairs,model.reader.eval(),x,17,0)
