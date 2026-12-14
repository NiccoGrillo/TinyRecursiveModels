import numpy as np
from .policy_report import compare,contrast,policy_values,split_early


def test_evaluator_order_by_seed():
    m = split_early(dict(joint_early=list(range(9))))
    assert m==dict(joint_early=[0,3,6],cross_early=[1,4,7],zero_early=[2,5,8])


def test_matched_opposite():
    y = np.arange(48,dtype=float).reshape(3,16)
    a = np.array([[0,5,14],[1,8,7]])
    value,site,pair = policy_values(y,a)
    assert np.array_equal(pair,[[0,.5,-.5],[0,-.5,.5]])
    assert np.allclose(site+pair,value)


def test_pooled_sign_and_unequal_pool_size():
    ids = np.arange(192).repeat(2)
    d = np.tile([[1.,-1.],[0,0],[1.,1.]],(1,192))
    result = contrast(ids,d)
    assert np.allclose(result["ci"],100/3)
    assert np.allclose(contrast(ids,d,np.arange(384)%2==0)["ci"],200/3)


def test_joint_and_cross_controls():
    n = 192
    actions = [dict(action=np.full(n,4),orientation=np.zeros((n,6),int))]*3
    joint = [dict(action=np.full(n,5),orientation=np.ones((n,6),int))]*3
    y = np.zeros((n,16,3),float)
    y[:,5::2] = 1
    moves = {k:actions for k in ("parent","leader","runner","add","unordered","impact","zero",
                                "cross","mass","predicted")}
    moves["mass"] = actions[:1]
    r = compare(dict(index=np.arange(n)*64,prior=[False]*n,included=np.ones((n,4),int),
                     outcome=y,moves=dict(moves,joint=joint)))
    assert r["gate"]["binding"]
    assert r["joint_minus"]["parent"]["sites"]["pp"]==0
    assert r["joint_minus"]["parent"]["pairing"]["pp"]==100
    assert r["joint_minus"]["parent"]["no_true_pair"]["0"] is None
