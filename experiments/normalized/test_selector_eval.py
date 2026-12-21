from types import SimpleNamespace
import pytest
import numpy as np
from .selector_eval import grade


def test_grade_counts_paths_not_just_changed_indices():
    x = np.full((2,6),2,dtype=np.int32)
    y = x.copy()
    y[:,2] = 5
    g = np.broadcast_to(y[:,None,None],(2,8,3,6)).astype(np.uint8)
    g[:,1,2,1] = 5
    g[:,2,1,0] = 5
    g[:,3,0,0] = 1  # valid route with extra off-path change
    g[:,4,2,:] = 2
    choices = np.array([[17,10,3,20,7],[0,2,7,10,17]],dtype=np.uint8)
    calls = []

    def score(query,grid,label):
        calls.append(grid.tobytes())
        return dict(shortest_path=bool(grid[2]==5))

    maze = SimpleNamespace(score_maze=score)
    results,flags,switches = grade(maze,x,y,dict(grids=g,choices=choices))
    assert len(calls)==10 and flags["exact"].shape==(2,24)
    assert results["scalar"]["shortest"].all() and not results["scalar"]["strict"][0]
    assert not results["energy"]["shortest"][0]
    assert switches["local"] == dict(changed=1,both_strict=1,both_alternates=1)
    assert switches["vote"]["both_strict"]==2
    assert results["available"]["exact"].all()
    choices[0,0] = 24
    with pytest.raises(ValueError):
        grade(maze,x,y,dict(grids=g,choices=choices))
