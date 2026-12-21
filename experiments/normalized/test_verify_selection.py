import numpy as np

from .verify_selection import depth


def test_repeated_earlier_solutions_count_once_and_reappearances_are_excluded():
    hit = np.zeros((1,5,8,3),bool)
    hit[0,0,0,0:2] = True
    hit[0,1,1,:] = True
    hit[0,2,2,1] = True
    hit[0,3,2,2] = True
    select = np.array([[[0,0],[1,1],[2,2],[2,2],[0,2]]])
    r = depth({"exact":hit},{"full":select})["exact"]
    assert r["at_time"]==[2,3,2] and r["by_time"]==[2,3,4]
    assert r["early_only"]==2
    assert r["realized"]["full"]==dict(early_only_correct=1,time_of_pick=[1,1,3])
