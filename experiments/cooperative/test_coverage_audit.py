from itertools import combinations
import numpy as np
import pytest
from .coverage_audit import categories, split_average, width_audit


def test_separate_novelty_and_success():
    valid=np.array([True,False,True,False,True])
    new=np.array([True,True,False,False,True])
    covered=np.array([False,False,True,False,True])
    r=categories(covered,valid,new)
    assert r["missed"]==dict(n=3,new_valid=1,new_invalid=1,repeat_valid=0,repeat_invalid=1)
    assert r["covered"]["repeat_valid"]==r["covered"]["new_valid"]==1
    with pytest.raises(ValueError):
        categories(~covered,valid,new)


def test_same_slot_vs_two_checkpoints():
    flags=np.zeros((3,4,8),dtype=bool)
    flags[np.arange(3),np.arange(3),:]=True
    rows=width_audit(flags)
    for row in rows.values():
        assert row["paired_decisions"]==24
        assert row["base_pct"]==25 and row["split_pct"]==50
        assert row["gains"]==6 and row["losses"]==0
        assert row["all_subsets_pct"]==50


def test_all_subsets_matches_enumeration():
    flags=np.random.default_rng(42).random((3,5,8))<.13
    def failure_average(n):
        return np.mean([~flags[:,:,c].any(2) for c in combinations(range(8),n)],axis=0)
    for k in (4,7):
        a,b=failure_average(k),failure_average(8-k)
        brute=np.mean([1-a[i]*b[j] for i in range(3) for j in range(3) if i!=j])
        assert split_average(flags,k)==pytest.approx(100*brute)
