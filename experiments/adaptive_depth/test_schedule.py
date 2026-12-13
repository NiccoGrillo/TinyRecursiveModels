"""Pure arithmetic and synthetic fixtures. No model fitting or inference."""
import numpy as np

from .schedule import ARMS, decide, evaluate
from .fit import SEEDS,targets


def fixture(n=64):
    c = np.full((n,25),.61)
    pc = np.full((n,6,5),.72)
    counts = np.full((n,25),30)
    pcounts = np.full((n,6,5),21)
    f = np.zeros((n,6,40))
    v = np.ones((n,6,2))
    v[...,0] = 0.
    return dict(c=c,pc=pc,counts=counts,pcounts=pcounts,exit=np.zeros(n,bool),features=f), {
        k:v.copy() for k in ("depth","bin",*(str(s) for s in SEEDS))}


def test_gate_cost_eligibility_and_no_treatment_leak():
    d,v = fixture(128)
    d["exit"][:29] = True
    d["exit"][66:] = True
    for arm in ARMS:
        a = evaluate(d,v,arm,48)
        assert np.all(a[:,1]<=30)
        assert np.all(a[:,2]<=a[:,1])
        assert (a[:,1].reshape(2,64).sum(1)<=576).all()
        assert a[:64,1].sum()==576
        assert (a[d["exit"],1]==6).all()
        d2 = dict(d,counts=81-d["counts"],pcounts=81-d["pcounts"])
        assert np.array_equal(a[:,1:],evaluate(d2,v,arm,48)[:,1:])
        assert np.array_equal(a[:,1]-a[:,2],[4*bin(m).count("1") for m in a[:,3]])


def test_trials_restore_parent_and_retire_early():
    d,v = fixture()
    d["exit"][2:] = True
    d["pc"][0,0,1] = .99
    d["c"][1,5] = .99
    a = evaluate(d,v,"early",48)
    assert a[0,1:].tolist()==[10,6,1,26]
    assert a[1,1:].tolist()==[18,14,1,5]
    assert evaluate(d,v,"every",48)[1,1]==11
    assert evaluate(d,v,"short",48)[1,1]==12


def test_counterfactual_rewards_and_unseen_probe_outcomes():
    d,v = fixture()
    d["pc"][0,0,1] = .995
    d["pcounts"][0,0,1] = 81
    d["c"][0,6] = .999
    d["counts"][0,6] = 81
    d["exit"][1:] = True
    _,target,stages = targets(d)
    assert stages.tolist()==[0,1]
    assert np.allclose(target[0],[2/3,1])
    assert np.allclose(target[1],[1,2/3])
    d["pc"][:] = 0.
    d["c"][:,1:] = 0.
    a = evaluate(d,v,"cycle",48)
    assert a[0,1:].tolist()==[30,18,7,0]


def test_pool_independence_and_duplicate_labels():
    d,v = fixture(128)
    b = evaluate(d,v,"learn-17",48)
    d["exit"][:64] = True
    assert np.array_equal(b[64:],evaluate(d,v,"learn-17",48)[64:])
    d["pc"][:]=.61
    assert (evaluate(d,v,"early",48)[:,4]==0).all()
