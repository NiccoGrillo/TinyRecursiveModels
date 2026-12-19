"""Synthetic tests of the all-start, final-exchange accounting."""
import json
import sys

import numpy as np
import pytest

from experiments.alternative_descent import final_pool, report, test_report


def empty_run():
    shape = (2, 2, 1000, 5)
    data = dict(exact=np.zeros(shape, bool), all_wrong=np.ones(shape, np.int8),
                winner=np.zeros(shape[:-1], np.int8))
    return report.Run(dict(seed=17), data)


def test_pool_is_not_the_winning_starts_triplet():
    full, replay = empty_run(), empty_run()
    wrong, exact = full.data['all_wrong'], full.data['exact']
    wrong[:, :, :192, :] = 0       # excluded
    exact[:, :, :192, :] = True
    wrong[0, 1, 192, 4] = 0         # different start from the final winner
    exact[0, 1, 192, 0] = True
    wrong[0, 1, 193, 1:3] = 0      # two exact triplets lost in one pool
    exact[0, 1, 194, 0] = True     # selected after no lane was exact
    exact[0, 1, 195, 4] = True     # available, not selected
    wrong[1, 1, 194, 0] = 0         # a different draw from the rescue
    exact[1, 0, 193, 0] = True     # a different budget
    replay.data['exact'][0, 1, [192, 195], 0] = True
    replay.data['all_wrong'][:] = 0   # should not determine the subset
    out = final_pool.availability([full], 336, [replay])
    table = out['pooled']
    assert out['fits']['17'] == dict(table, discordant_without_pre=[
        dict(draw=12341, row=194, exact_policy='intact'),
        dict(draw=12341, row=195, exact_policy='self')])
    assert table['pre_vs_final'] == dict(neither=1611, first_only=2, second_only=2, both=1)
    assert (table['pre'], table['final'], table['union']) == (3, 3, 5)
    assert table['selected_without_pre'] == 1
    assert table['intact_vs_self_selected_when_intact_pre_absent'] == dict(
        neither=1611, first_only=1, second_only=1, both=0)
    assert final_pool.availability([full], 168)['pooled']['pre_vs_final'] == dict(
        neither=1615, first_only=0, second_only=1, both=0)


def test_pairing_keeps_selection_separate_from_availability():
    base, fit = empty_run(), empty_run()
    for r in (base, fit):
        r.data['exact'][0, 1, 192:194, 2] = True
    base.data['winner'][0, 1, 192] = 2
    fit.data['winner'][0, 1, 193] = 2
    fit.data['exact'][0, 1, 194, 0] = True
    fit.data['exact'][0, 1, 192, 1] = True
    counts = final_pool.release_vs_serial(base, fit, 336)
    assert counts['selected'] == dict(neither=1613, first_only=1, second_only=2, both=0)
    assert counts['selected_when_both_available'] == dict(neither=0, first_only=1, second_only=1, both=0)
    assert counts['selected_when_exact_masks_match'] == dict(neither=1613, first_only=0, second_only=1, both=0)


def test_non_branch_flags_and_unpaired_arrays_rejected():
    run = empty_run()
    run.data['all_wrong'][:] = -1
    with pytest.raises(ValueError, match='branching'):
        final_pool.pools(run, 336)
    with pytest.raises(ValueError, match='paired'):
        final_pool.paired(np.zeros((2, 3), bool), np.zeros((3,), bool))
    with pytest.raises(ValueError, match='matched self'):
        final_pool.availability([empty_run()], 336, [])


def test_cli_requires_replays_and_keeps_fits_separate(tmp_path, monkeypatch):
    for arm, seeds in report.SEEDS.items():
        for seed in seeds:
            test_report.save_job(tmp_path, arm, seed)
    test_report.save_job(tmp_path, 'opposed', 53, recipe='d4')
    test_report.save_job(tmp_path, 'opposed', 17, mode='self')
    with pytest.raises(ValueError, match='Both opposed'):
        final_pool.analyze(tmp_path)
    test_report.save_job(tmp_path, 'opposed', 53, mode='self')
    out = tmp_path / 'final.json'
    monkeypatch.setattr(sys, 'argv', ['final_pool.py', str(tmp_path), '--out', str(out)])
    final_pool.main()
    result = json.loads(out.read_text())
    assert result['exploratory'] and len(result['outcomes_sha']) == 8
    full = result['budgets']['336']
    assert full['opposed']['pooled']['observations'] == 3232
    assert full['opposed']['pooled']['final'] == 160
    assert full['opposed']['fits']['53']['final'] == 40
    assert full['opposed']['pooled']['selected_without_pre'] == 0
    assert result['opposed_union_across_both_budgets']['available'] == 3232
    assert result['selection_examples'][0]['serial']['winner'] == 1
    assert result['branch_examples'][0]['runs']['serial17']['starts_with_exact_pre'] is None
