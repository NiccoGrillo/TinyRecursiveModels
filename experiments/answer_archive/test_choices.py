"""Synthetic ordering tests for deployment and history interventions."""
import numpy as np
import pytest
import torch

from .choices import panel, pick, baselines, ProbeContext, NAMES
from .reader import Reader
from .test_reader import example


def test_panel_order():
    a = np.arange(6*4*5*8).reshape(6,4,5,8)
    grids = np.stack((a,-a),-1)
    v = panel(grids)
    np.testing.assert_array_equal(v[:,:,0],panel(a))
    for k,j in enumerate((0,1,3)):
        for t in range(5):
            np.testing.assert_array_equal(v[t,k*8:k*8+8],grids[0,j,t])
    with pytest.raises(ValueError):
        panel(a[:3])
    assert len(set(NAMES))==len(NAMES)


def test_ties_over_whole_grids():
    y = torch.arange(24*2).reshape(1,24,2).repeat(3,1,1)
    y[:,1] = y[:,9]
    y[:,16] = y[:,8]
    y[2,17] = y[2,8]
    e = torch.ones(3,24)
    e[1,16] = 0.
    e[2,1] = 0.
    result = baselines(y,e)
    assert result["terminal"].tolist()==[16,16,16]
    assert result["archive"].tolist()==[0,16,1]
    assert result["plurality"].tolist()==[1,16,8]
    with pytest.raises(ValueError):
        baselines(y[:,:23],e)


def test_read_index_bounds():
    a = np.zeros((2,6,24),bool)
    ids = np.full((2,6),21,np.uint8)
    a[:,3,21] = True
    assert np.array_equal(pick(a,ids),a[:,:,21])
    for bad in (ids.astype(float),ids+3,-ids.astype(int),ids[:1]):
        with pytest.raises(ValueError):
            pick(a,bad)


class Probe(ProbeContext,Reader):
    pass


def test_integrity_of_shuffle_interventions():
    torch.manual_seed(333)
    x,y,e,_ = example()
    m = Probe("joint",shape=(6,6),width=16)
    m.record = torch.nn.Identity()
    one = m.symbols[y]
    true,shared = m.context(one,4,"joint")
    raw,rotated = m.context(one,4,"shuffle")
    assert not torch.equal(raw,true)
    m.intervention = "anchored"
    own,pooled = m.context(one,4,"joint")
    torch.testing.assert_close(pooled,rotated)
    for i in range(3):
        torch.testing.assert_close(own[:,4*i:4*i+4,:,6*i:6*i+6],one[:,4*i:4*i+4])
    assert not torch.equal(own,true)
    m.intervention = "others"
    own,pooled = m.context(one,4,"joint")
    torch.testing.assert_close(own,true)
    # A linear record only exposes marginal votes, which must be unchanged.
    torch.testing.assert_close(pooled,shared)
    m.record = torch.nn.Sequential(torch.nn.Linear(18,9),torch.nn.SiLU())
    own,pooled = m.context(one,4,"joint")
    m.intervention = None
    true,shared = m.context(one,4,"joint")
    torch.testing.assert_close(own,true)
    assert not torch.allclose(pooled,shared)
    for j in range(4):
        # A change in the recipient itself must enter the mean through its real triple.
        candidate = one.clone()
        candidate[:,j] = candidate[:,j].roll(1,-1)
        m.intervention = "others"
        _,after = m.context(candidate,4,"joint")
        m.intervention = None
        _,expected = m.context(candidate,4,"joint")
        torch.testing.assert_close(after[:,j]-pooled[:,j],expected[:,j]-shared[:,j])


def test_full_unchanged_nomination_set():
    torch.manual_seed(277)
    x,y,e,_ = example()
    m = Probe("joint",shape=(6,6),width=16)
    with torch.no_grad():
        m.confidence[-1].weight.normal_()
    truth = m(x,y,e)
    for mode in ("anchored","others"):
        m.intervention = mode
        probe = m(x,y,e)
        torch.testing.assert_close(probe.keep,truth.keep)
        assert not torch.equal(probe.score,truth.score)
        assert probe.score.isfinite().all()


def test_recovery_and_seed_weighting():
    from .report import evaluate
    e = np.ones((2,6,24),np.float32)
    y = np.zeros_like(e,dtype=bool)
    ids = {k:np.zeros((2,6),np.uint8) for k in NAMES}
    ids["terminal"][:,:] = 16
    ids["joint"][:,:] = 8
    # Positive in fit one. Fit two loses the same layouts. Average zero.
    y[0,1:5,8] = y[1,1:5,0] = True
    y[:,2,17] = True
    fields = dict(strict=y,shortest=y,exact=y)
    result = evaluate(ids,e,fields)
    p = result["primary"]
    assert p["gains"]==[4,0] and p["losses"]==[0,4]
    assert p["change_pp"]==0 and p["low_pp"] is None and not result["all_three"]
    assert result["results"]["strict"]["selected"]["joint"]["recovered_only_at_earlier_clocks"]==[3,0]
    ids["terminal"][0,0]=17
    with pytest.raises(ValueError):
        evaluate(ids,e,fields)


def test_eval_bundle_sources_are_nested():
    from .audit_records import sources
    a,b,c = [sources(name) for name in ("collect","fit","score")]
    assert a.items()<b.items()<c.items()
    assert c.keys()-b.keys()=={"score.slurm","evaluate.py","choices.py","budget.py"}
    assert b.keys()-a.keys()=={"reader.py","fit.py","READERS.md"}


@pytest.mark.parametrize("k,t",[(4,42),(2,84),(4,84),(4,168)])
def test_visible_private_parity_and_no_future(k,t):
    from .budget import indices,visible
    from .test_reader import fixture
    x,y,e,_ = example()
    model = fixture("private")
    ix = indices(4,k,t)
    full = model(x,y,e)
    d = visible(model,x,y[:,ix],e[:,ix],k,t)
    torch.testing.assert_close(d.score,full.score[:,ix],rtol=2.e-5,atol=2.e-5)
    assert d.keep.all()
    with pytest.raises(ValueError):
        visible(fixture("joint"),x,y[:,ix],e[:,ix],k,t)
    if t<168:
        # A future identical grid with lower energy cannot erase an early candidate.
        y[:,8] = y[:,0]
        e[:,8] = e[:,0]-1
        assert not model(x,y,e).keep[:,0].any()
        assert visible(model,x,y[:,ix],e[:,ix],k,t).keep[:,0].all()


def test_same_number_of_readings_different_budget_support():
    from .budget import indices
    from .budget_report import pool,contrast
    assert len(indices(8,4,84))==len(indices(8,8,42))==8
    e = np.ones((2,6,24),np.float32)
    y = np.zeros_like(e,dtype=bool)
    ids = np.full((2,6),8,np.uint8)
    y[:,:,8] = True
    y[:,2,7] = True
    y[:,0,16] = True
    a = pool(e,y,ids,8,4,84)
    b = pool(e,y,ids-1,8,8,42)
    assert a["private"].all() and b["available"].sum()==2
    v = contrast(a,b)
    assert v["private"]["gains"]==[5,5] and v["energy"]["gains"]==[0,0]
    assert v["private"]["change_pp"]==v["learned_minus_energy"]["change_pp"]
    with pytest.raises(ValueError):
        pool(e,y,ids,8,8,42)
    with pytest.raises(ValueError):
        pool(e,y,ids+8,8,4,84)


def test_distinguish_what_the_reader_rescues():
    from .failure_types import describe
    x = np.full((2,900),2)
    x[:,0]=3
    x[:,2]=4
    y = x.copy()
    y[:,1]=5
    grids = np.broadcast_to(y[:,None],(2,24,900)).copy()
    grids[:,0,1] = 2
    grids[1,0,30:33] = 5
    flags = np.ones((2,24),bool)
    flags[:,0] = False
    ids = {k:np.full((2,2),1,np.uint8) for k in NAMES}
    ids["archive"][:] = 0
    data = describe(0,0,x,y,grids,flags,ids)
    base = data["archive"]["missed_available"]
    assert base["broken"]==base["longer"]==1
    assert data["private"]["rescued_from_archive"]==base
