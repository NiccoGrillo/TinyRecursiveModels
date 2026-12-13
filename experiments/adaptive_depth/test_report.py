"""Synthetic checks of population, comparison and gate logic."""
import numpy as np
import pytest
from .report import COMPARATORS, SWAPS, N, SIZE, POOLS, check, decide, paired


def test_resample_pools_not_individuals_and_fits():
    first = np.zeros((N,3),bool)
    second = first.copy()
    first[::SIZE,0] = True
    second[1::SIZE,1] = True
    result = paired(first,second)
    assert result["net"]==[POOLS,-POOLS,0]
    assert result["ci"]==[0.,0.]
    assert result["pools"]==[0,POOLS,0]
    first[2::SIZE,2] = True
    actual = paired(first,second)
    assert np.allclose(actual["ci"],100/(3*SIZE))
    assert np.allclose(actual["pp"],100/(3*SIZE))


def test_reject_uncharged_offer_and_broken_exit():
    exits = np.zeros(N,bool)
    first = np.full(N,20)
    a = np.tile([20,6,6,0,0],(N,1))
    a[1] = [81,10,6,1,25]
    check(a,48,exits,first)
    a[1,3] = 2
    with pytest.raises(AssertionError):
        check(a,48,exits,first)
    a[1,3] = 1
    exits[1] = True
    with pytest.raises(AssertionError):
        check(a,48,exits,first)


def test_separate_practical_and_mechanism_gates():
    def condition():
        d = {arm:{b:dict(net=[81,78,79],ci=[.12,1.],pp=.6) for b in (*COMPARATORS,*SWAPS)}
             for arm in ("learn","early")}
        return dict(comparisons=d)
    reports = {w:condition() for w in ("64-48","32-48","live-48")}
    d = reports["64-48"]["comparisons"]["learn"]
    assert decide(reports)["specific"]
    d["sites"]["ci"][0] = 0.
    assert decide(reports)["learned"] and not decide(reports)["specific"]
    d["shuffle"]["ci"][0] = -.02
    assert not decide(reports)["learned"] and decide(reports)["early_secondary"]
    reports["32-48"]["comparisons"]["early"]["serial"]["net"] = [15,0,5]
    assert not decide(reports)["early_secondary"]
