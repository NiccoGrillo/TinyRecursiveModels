import numpy as np
import pytest

from .metrics import policies, paired, score


class Dummy:
    EMPTY, PATH = 2,5
    @staticmethod
    def score_maze(x, grid, y):
        return {"shortest_path": bool((grid == 5).sum() == 1)}


def test_label_blind_energy_choice_and_strict_scoring():
    x,y = np.array([[1,2,2]]), np.array([[1,2,5]])
    pred = np.array([[[[1,2,5],[1,5,2],[5,2,2],[1,2,5]]]])
    res = score(pred,x,y,Dummy)
    assert res["exact"].tolist() == [[[True, False, False, True]]]
    assert res["strict"].tolist() == [[[True, True, False, True]]]
    assert res["shortest"].all()
    assert res["first"].tolist() == [[[0,1,2,0]]]
    pools = policies(np.array([[6.,6.,5.,8.]]), res["strict"][0], res["first"][0])
    assert pools[2]["winner"][0] == 0
    assert pools[4]["available"][0] and pools[4]["overlooked"][0]
    assert pools[4]["displaced"][0] and pools[4]["unique"][0] == 3


def test_new_candidates_can_win_or_lose():
    energy = np.array([[3.,2.,4.,5.],[2.,4.,1.,0.]])
    valid = np.array([[False,True,True,False],[False,False,True,False]])
    out = policies(energy,valid,np.tile(np.arange(4),(2,1)))
    assert out[2]["rescued"].tolist() == [True,False]
    assert out[4]["added"].tolist() == [False,True]
    assert out[4]["overlooked"].tolist() == [False,True]
    with pytest.raises(ValueError):
        policies(energy[:,:3],valid[:,:3],np.zeros((2,3)))


def test_paired_uses_layout_as_unit_and_no_zero_variance_interval():
    a = np.array([[1,0,1,0,1]],bool)
    b = np.array([[0,1,0,0,1]],bool)
    r = paired(a,b)
    assert r["gains"] == [2] and r["losses"] == [1] and r["change_pp"] == 20
    same = paired(np.tile(a,(2,1)),np.tile(b,(2,1)))
    assert same["low_pp"] == r["low_pp"] and same["high_pp"] == r["high_pp"]
    assert paired(a,a)["low_pp"] is None
