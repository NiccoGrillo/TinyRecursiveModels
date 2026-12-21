"""Synthetic fixtures, including replicated fit outcomes and discordant paths."""
import json
import numpy as np
import pytest
from . import paired as p


def fixture():
    choices = {k:np.zeros((3,1000,2),np.int32) for k in p.METHODS}
    choices["full"][:,:,0] = 1
    flags = {k:np.zeros((3,1000,8,3),bool) for k in p.METRICS}
    for v in flags.values():
        v[:,:90,1,0]=True
        v[:,100:110,0,0]=True
    for k in ("shortest","strict"):
        flags[k][:,:30,0,0] = True
    return choices,flags,p.SEEDS,np.arange(1000)


def test_primary_and_tie_switches():
    result = p.score(*fixture())
    json.dumps(result,allow_nan=False)
    m = result["metrics"]["exact"]
    assert result["passes"] and m["gains"]==270 and m["losses"]==30
    assert result["switches"]["net_exact_from_ties"]==90
    assert m["by_seed_pp"]==[8]*3
    assert result["metrics"]["strict"]["by_seed_pp"]==[5]*3
    assert m["rates"]["full"]["overlooked"]==30
    # 1,000 distinct layouts. Replicating the same outcomes across seeds
    # cannot shrink the half-width for this fixture to the 3,000-row value.
    lo,hi = m["paired_ci95_pp"]
    assert 5.8<lo<6.4 and 9.6<hi<10.2


def test_one_negative_seed_and_zero_switches_are_not_support():
    choices,flags,seeds,rows = fixture()
    flags["exact"][2,:,1,0]=False
    r = p.score(choices,flags,seeds,rows)
    assert r["metrics"]["exact"]["paired_ci95_pp"][0]>0 and not r["passes"]
    choices["full"][:]=0
    r = p.score(choices,flags,seeds,rows)
    assert not r["passes"] and r["metrics"]["exact"]["paired_ci95_pp"] is None


def test_reject_incomplete_or_impossible_result():
    choices,flags,seeds,rows = fixture()
    with pytest.raises(ValueError):
        p.score(choices,flags,seeds,rows[::-1])
    choices["energy"][0,0,1]=3
    with pytest.raises(ValueError):
        p.score(choices,flags,seeds,rows)
    choices["energy"][:]=0
    flags["strict"][:]=False
    with pytest.raises(ValueError):
        p.score(choices,flags,seeds,rows)
