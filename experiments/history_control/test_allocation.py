"""Fixture checks for the retrospective fixed-slot calculation."""
import numpy as np
import pytest

from .allocation import choose, contrast, planning_scores


def test_separate_native_batches_preserve_reader_and_solver():
    scores = np.arange(32.0)[None, None, :].repeat(2, 0).repeat(4, 1)
    scores[1, 2] *= -1
    mask = choose(scores)
    assert np.where(mask[0, 0])[0].tolist() == [*range(5), *range(16, 21)]
    assert np.where(mask[1, 2])[0].tolist() == [*range(11, 16), *range(27, 32)]
    assert mask.reshape(-1, 16).sum(1).tolist() == [5] * 16
    assert np.array_equal(choose(np.zeros_like(scores)), np.broadcast_to(mask[0, 0], mask.shape))
    with pytest.raises(ValueError):
        choose(scores[:, :, :-1])
    with pytest.raises(ValueError):
        choose(scores, k=17)


def test_trigger_uses_standalone_answer_and_early_energy_only():
    chosen = np.zeros((16, 4), dtype=np.uint8)
    chosen[:, 2] = 4
    first = np.arange(16.0)[:, None, None] * np.ones((16, 4, 8))
    first[:, :, 4] *= -1
    energy = np.arange(16.0)[:, None] + np.arange(8)[None, :]
    score, base = planning_scores(first, energy, chosen)
    assert np.array_equal(score[:, 0], -score[:, 2])
    assert np.array_equal(score[:, 2], base[:, 0])
    assert np.all(base == base[:, :1])
    with pytest.raises(ValueError):
        planning_scores(first, np.zeros((16, 24)), chosen)
    with pytest.raises(ValueError):
        planning_scores(np.zeros((16, 4, 24)), energy, chosen)
    with pytest.raises(ValueError):
        planning_scores(first, energy, chosen + 8)


def test_bootstrap_whole_batches():
    a = np.zeros((2, 4, 32), bool)
    b = a.copy()
    a[:, :, :16] = True
    b[:, :, 16:] = True
    outcome = contrast(a, b)
    assert outcome["wins"] == outcome["losses"] == 128
    assert outcome["change_pp"] == 0
    assert outcome["low_pp"] == -100 and outcome["high_pp"] == 100
