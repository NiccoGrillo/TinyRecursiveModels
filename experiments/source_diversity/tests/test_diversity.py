"""Tests of source-local identifiers and error accounting, no trained models."""
import numpy as np
import pytest

from ..diversity import drift, local_first


def test_source_scope():
    rng = np.random.default_rng(42)
    grid = rng.integers(1, 6, (5, 3, 8, 900), dtype=np.uint8)
    grid[:, :, [2, 4, 7]] = grid[:, :, :1]
    grid[:, :, 6] = grid[:, :, 5]
    expected = np.array([0, 1, 0, 3, 4, 5, 5, 4], np.uint8)
    assert (local_first(grid) == expected).all()
    with pytest.raises(ValueError):
        local_first(grid[:, :2])


def test_count_grid_and_answer_drift_separately():
    g = np.zeros((3, 4, 8, 900), dtype=np.uint8)
    g[1, 2, 0] = 4
    g[2, 3, 2] = 1
    choices = np.zeros((3, 4, 4), dtype=np.uint8)
    choices[1, 2, 0] = 2
    assert drift(g, choices) == dict(changed_lanes=2, changed_answers=3)
