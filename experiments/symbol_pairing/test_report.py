"""Check sign conventions, denominator, controls and archive checks without a model."""
import numpy as np
from .report import ARMS, DIRECT, COHERENT, Pools
from .report import membership, fits, check_tables, policy_data, evaluate, run_cost


def test_membership_and_fit_metadata():
    assert len(membership())==49152
    assert check_tables()==dict(n=7356,steps=2166912)
    assert run_cost(("fresh","fit"))["seconds"]==1941
    assert len(fits("fit"))==3


def test_seed_average_and_reweighted_denominator():
    pool = Pools(np.repeat(np.arange(768)*64,2),draws=123)
    mask = np.tile([[True,False],[True,True]],(768,1))
    first = np.tile([[1.,-99.],[0.,0.]],(768,1))
    r = pool.compare(np.stack((first,first*0)),mask)
    assert r["n"]==768*3
    assert np.allclose([r["pp"],*r["ci"]],100/6)
    assert np.allclose(r["seed"],[100/3,0])


def test_nonfactorizable_cycle():
    gap = np.array([1,0,1,-1,0,1])
    assert np.abs(gap).sum()==4 and (COHERENT@gap).max()==2


def test_counterfactual_pairing():
    n = 768
    ids = np.arange(n)*64
    y = np.zeros((n,16,3),float)
    y[:,4::2,0] = 1
    y[:,7,0] = 1
    y[:,6,0] = 0
    target = np.ones((n,6),int)
    target[:,1] = -1
    a = dict(direction=target.tolist(),pair=[0]*n,classification=(target<0).astype(int).tolist())
    b = dict(direction=(-target).tolist())
    moves = {k:[b]*(1 if k in DIRECT[1:7] else 3) for k in (*ARMS,*DIRECT[1:])}
    moves["joint"] = [a]*3
    shared = np.zeros((n,6),bool)
    shared[:,0] = True
    obs = dict(index=ids,prior=[False]*n,target=target,shared=shared,moves=moves,
               outcome=y,read_seconds={},equivariance=[],shared_maps=False)
    report = evaluate(obs,["u"*64]*49152,Pools(ids,draws=10))
    assert report["tests"]["joint"]
    assert report["arms"]["joint"]["three_class"]==100
    assert np.isclose(report["arms"]["joint"]["over_coin"]["pp"],100/6)
    assert np.isclose(report["arms"]["parent"]["joint_minus"]["pp"],100/3)
    assert np.isclose(report["arms"]["joint"]["minus_repeat"]["pp"],100/3)
    assert report["groups"]["disjoint"]["pairs"]==5*n
    obs["prior"][:2] = [True]*2
    assert policy_data(obs)[6]["main"].sum()==(n-2)*6
