"""Synthetic mixed-checkpoint pool tests. No model or puzzle data needed."""
import json
import sys

import numpy as np
import pytest

from experiments.alternative_descent import mixed_pool, report, test_report


def empty():
    shape = (2, 2, 1000, 5)
    data = dict(exact=np.zeros(shape, bool), strict=np.zeros(shape, bool),
                energy=np.zeros(shape), winner=np.zeros(shape[:-1], np.int8))
    return report.Run({}, data)


def test_opposite_draws_before_and_after_selection():
    serial, released = empty(), empty()
    a, b = serial.data['exact'], released.data['exact']
    a[:, :, :192] = True          # old exposed rows
    b[:, 1, 200:] = True          # wrong budget
    a[0, 0, [192, 194], 1] = True
    b[0, 0, [193, 195], 0] = True
    a[1, 0, 195, 4] = True
    b[1, 0, 194, 4] = True
    a[0, 0, 196, 4] = True
    a[1, 0, 196, 0] = True       # first draw wins a tie across draws
    serial.data['strict'][:] = a
    released.data['strict'][:] = b
    released.data['strict'][0, 0, 197, 0] = True
    pending = []
    out = mixed_pool.endpoint(serial, released, 'exact', pending)
    assert out['serial']['available']['solved'] == 4
    assert out['serial']['selected']['solved'] == 0
    assert out['released']['available']['solved'] == 3
    assert out['released']['selected']['solved'] == 2
    assert out['mixed']['available']['solved'] == [3, 3]
    assert out['mixed']['either_five_way_winner']['solved'] == [0, 3]
    assert out['mixed']['selected'] is None
    result = out['mixed_minus_homogeneous_available']
    assert result['serial']['gains'] == [0, 1]
    assert result['serial']['losses'] == [1, 2]
    assert result['released']['gains'] == [2, 1]
    assert result['released']['losses'] == [2, 1]
    assert pending[0][0].shape == (808,)
    np.testing.assert_equal(pending[0][0][:5], [-.5, .5, -.5, -.5, 0])
    assert mixed_pool.endpoint(serial, released, 'strict', [])['mixed']['available']['solved'] == [3, 4]


def test_cannot_be_exact_and_non_strict():
    run = empty()
    run.data['exact'][1, 0, 192, 1] = True
    with pytest.raises(ValueError, match='strict'):
        mixed_pool.bank(run, 'exact')


def test_paired_bootstrap_matches_direct_puzzle_resampling():
    vectors = np.random.default_rng(42).integers(-2, 3, size=(31, 4)) / 2
    indices = np.random.default_rng(201212).integers(31, size=(253, 31))
    expected = 100 * np.quantile(vectors[indices].mean(axis=1), [.025, .975], axis=0).T
    np.testing.assert_allclose(mixed_pool.intervals(vectors, count=253), expected)


def test_cli_separates_recipes_and_retains_trace(tmp_path, monkeypatch):
    for arm, seeds in report.SEEDS.items():
        for seed in seeds:
            test_report.save_job(tmp_path, arm, seed)
    test_report.save_job(tmp_path, 'serial', 17, recipe='d4')
    out = tmp_path / 'mixed.json'
    monkeypatch.setattr(sys, 'argv', ['mixed_pool.py', str(tmp_path), '--out', str(out)])
    mixed_pool.main()
    result = json.loads(out.read_text())
    assert result['exploratory'] and result['charged_steps'] == 1680
    assert result['runs']['serial']['job'] == 'original-serial-17-full'
    assert result['metrics']['exact']['mixed_minus_homogeneous_available']['serial']['ci95_pp'] == [0, 0]
    assert result['examples'][0]['row'] == 621
    assert result['examples'][0]['released'][1]['winner'] == 1
