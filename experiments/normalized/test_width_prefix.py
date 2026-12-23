"""Intervention-free W1 replay. Synthetic grids are represented by equality IDs."""
import numpy as np
import pytest

from . import width_prefix as w


def test_duplicate_energy_before_score_and_stable_tie():
    keys = np.array([[0, 0, 2], [1, 1, 3]])
    energy = np.array([[8., 7., 8.], [3., 3., 4.]])
    scores = np.array([[8., 3., 4.], [2., 7., 2.]])
    assert w.pick(keys, energy, scores).tolist() == [2, 0]
    scores[0, 1] = np.nan
    with pytest.raises(ValueError):
        w.pick(keys, energy, scores)


def test_late_path_retrieval_and_displacement():
    keys = np.tile(np.arange(64), (4, 1))
    scores = -keys.astype(float)
    grades = np.zeros_like(keys, dtype=bool)
    # A sole late solution in the lowest rank, a solution on a new start,
    # an earlier correct answer displaced, and a sole late success at rank 1.
    grades[0, 39] = grades[1, 8] = grades[2, 0] = grades[3, 32] = True
    scores[:, [39, 8, 32]] = 1.
    scores[0, 39] = 2.
    args = (keys, keys, scores, grades, scores[:, :8])
    result = w.replay(*args, np.zeros(4, dtype=int), scores)
    assert result['low_rescues'][0].tolist() == [True, False, False, False]
    assert result['high_rescues'][0].tolist() == [False, False, False, True]
    assert result['fresh_rescues'][0].tolist() == [False, True, False, False]
    assert result['low_spoiled_by_added_pick'][0].tolist() == [False, False, True, False]
    assert result['low_retrieved_rescues'][0].sum() == 1
    assert result['all_found'][0].sum() == 3
    assert result['late_favorite'][0].sum() == 1
    with pytest.raises(ValueError):
        w.replay(*args, np.ones(4, dtype=int), scores)


def test_clustered_pairing_cancels_within_layout():
    a = np.zeros((2, w.N), dtype=bool)
    a[0] = True
    assert w.paired(a, ~a) == dict(gain=w.N, loss=w.N, net_pp=0, descriptive_ci95_pp=None)
