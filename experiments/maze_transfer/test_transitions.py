"""Synthetic transitions only. No mazes, checkpoints or model execution."""
import json
import sys

import numpy as np
import pytest

from experiments.maze_transfer import report, transitions


BEFORE = ([0, 1, 2, 2, 0, 1, 1, 2], [0, 1, 2, 2, 1, 0, 1, 2])
AFTER = ([2, 2, 1, 0, 1, 0, 2, 2], [2, 2, 0, 1, 0, 0, 2, 2])


def job(*draws):
    routes, candidates = np.asarray(draws).transpose(1, 0, 2)
    assert np.array_equal(routes == 2, candidates == 2)
    return dict(exact=routes == 2, strict=routes > 0, exact_available=candidates > 0,
                exact_passed_over=candidates == 1)


@pytest.fixture
def jobs():
    return {('released', 0): job(BEFORE, BEFORE),
            ('original', 17): job(AFTER, BEFORE),
            ('original', 53): job(AFTER, AFTER),
            ('plain', 17): job(BEFORE, BEFORE),
            ('plain', 53): job(AFTER, BEFORE)}


def test_counts_reference_rows_and_decomposition(jobs):
    pairs = transitions.summarize(jobs)
    original = pairs['original_minus_released']
    fit = original['fits']['17']
    assert fit['pairs'] == 16
    counts = fit['selected_routes']
    assert counts['not_strict']['exact'] == counts['exact']['not_strict'] == 1
    assert counts['other_shortest']['exact'] == 2 and counts['exact']['other_shortest'] == 1
    assert fit['exact_candidates']['passed_over']['selected'] == 2
    assert fit['exact_candidates']['selected']['absent'] == 1
    for matrix in ('selected_routes', 'exact_candidates'):
        assert sum(sum(row.values()) for row in fit[matrix].values()) == 16
    changes = {name: x['delta_pp'] for name, x in fit['changes'].items()}
    assert changes == dict(exact=6.25, strict=0, other_shortest=-6.25, available=-6.25,
                           passed_over=-12.5, net_not_strict_to_exact=0,
                           net_other_shortest_to_exact=6.25)
    assert original['pooled']['pairs'] == 32
    assert original['pooled']['changes']['exact']['gains'] == 9
    assert original['pooled']['changes']['exact']['losses'] == 6
    assert pairs['original_minus_plain']['pooled']['changes']['exact']['delta_pp'] == 100*2/32
    assert pairs['plain_minus_released']['pooled']['changes']['exact']['delta_pp'] == 100*1/32


def test_cli_and_paired_maze_bootstrap(jobs, tmp_path, monkeypatch):
    out = tmp_path/'result.json'
    flags = tmp_path/'flags'

    def read(root, unique):
        assert root == tmp_path and unique == flags
        return jobs, np.zeros(8, bool), [{'job': 'demo', 'outcomes_sha': 'test'}], {'rows': 8}

    monkeypatch.setattr(report, 'read_jobs', read)
    monkeypatch.setattr(sys, 'argv', ['transitions', str(tmp_path), str(flags), '--out', str(out)])
    transitions.main()
    result = json.loads(out.read_text())
    assert result['descriptive'] and result['unique_routes'] == 0
    assert result['outcomes_sha'] == {'demo': 'test'}
    changes = result['comparisons']['original_minus_released']['pooled']['changes']
    idx = np.random.default_rng(201212).integers(8, size=(20000, 8))
    for name, effects in [('exact', [1, 1, -1, -1, 0, 0, 1, 0]),
                          ('net_other_shortest_to_exact', [0, 1, -1, 0, 0, 0, 1, 0])]:
        # Three paired runs change the same mazes. One is unchanged.
        direct = .75 * np.asarray(effects)[idx].mean(axis=1)
        expected = 100 * np.quantile(direct, [.025, .975])
        np.testing.assert_allclose(changes[name]['ci95_pp'], expected)


@pytest.mark.parametrize('flag', ['strict', 'exact_available', 'exact_passed_over'])
def test_bad_flags_rejected(jobs, flag):
    jobs['released', 0][flag][0, 2] ^= True
    with pytest.raises(ValueError, match='Selected|passed-over'):
        transitions.states(jobs, 'released')
