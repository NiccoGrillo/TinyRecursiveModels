"""Small synthetic CPU fixtures for independently scoring width deployments."""
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.normalized.width_grade import grade, outcomes


def panel():
    x = np.array([[3,2,2,4,1], [3,2,2,4,1]], dtype=np.int32)
    y = x.copy()
    y[0,1] = y[1,2] = 5
    bank = np.array([[3,5,2,4,1], [3,2,5,4,1], [3,5,2,4,2],
                     [3,2,2,4,1], [3,5,2,4,1]], dtype=np.uint8)
    grids = np.broadcast_to(bank, (2,*bank.shape)).copy()
    calls = []
    def score(query, candidate, label):
        calls.append((label.tobytes(), candidate.tobytes()))
        return {"shortest_path": (candidate[1:3] == 5).sum() == 1}
    return x, y, grids, SimpleNamespace(score_maze=score), calls


def test_grade_caches_only_within_a_layout_and_checks_off_path_cells():
    x, y, bank, maze, calls = panel()
    flags = grade(x, y, bank, maze)
    assert flags.dtype == np.bool_ and flags.shape == (2,5,3)
    assert len(calls) == len(set(calls)) == 8
    assert flags[0].tolist() == [[1,1,1],[0,1,1],[0,0,1],[0,0,0],[1,1,1]]
    assert flags[1].tolist() == [[0,1,1],[1,1,1],[0,0,1],[0,0,0],[0,1,1]]


def test_choice_indices_and_availability_are_relative_to_narrowed_panel():
    x, y, bank, maze, _ = panel()
    flags = grade(x, y, bank, maze)[:, [3,1,2]]
    picks = np.array([[1,0,2],[0,2,1]], dtype=np.uint8)
    result = outcomes(flags, picks)
    assert result.dtype == np.bool_ and result.shape == (2,4,3)
    assert result[0].tolist() == [[0,1,1],[0,0,0],[0,0,1],[0,1,1]]
    assert result[1].tolist() == [[0,0,0],[0,0,1],[1,1,1],[1,1,1]]


def test_supports_a_full_264_candidate_bank_and_large_picks_without_wrapping():
    x, y, bank, maze, calls = panel()
    g = np.broadcast_to(bank[:1,3:4], (1,264,5)).copy()
    g[0,263] = y[0]
    flags = grade(x[:1], y[:1], g, maze)
    assert len(calls) == 2 and flags.shape == (1,264,3)
    picked = outcomes(flags, np.array([[263,7,0]], np.uint16))
    assert picked[0,:,0].tolist() == [True,False,False,True]


def test_fails_closed_on_inconsistent_reference_or_invalid_panels():
    x, y, bank, maze, _ = panel()
    with pytest.raises(ValueError, match="exact"):
        grade(x, y, bank, SimpleNamespace(score_maze=lambda *a: {"shortest_path": False}))
    for g in (bank[:1], bank[:,:,:-1], bank[:,:0], bank.astype(int), bank+6):
        with pytest.raises(ValueError):
            grade(x, y, g, maze)
    with pytest.raises(ValueError):
        grade(x, y[:1], bank, maze)
    f = grade(x, y, bank, maze)
    p = np.zeros((2,3), dtype=int)
    for bad in (p-1, p+5, p.astype(float), p[:,:2], np.ma.array(p)):
        with pytest.raises(ValueError):
            outcomes(f, bad)
    for bad in (f[:,:0], f[:,:,:2], f.astype(int), np.ma.array(f), ~f):
        with pytest.raises(ValueError):
            outcomes(bad, p)
