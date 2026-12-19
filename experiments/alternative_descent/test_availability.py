"""Synthetic accounting checks. No solver, labels or real outcomes."""
import hashlib
import json
import sys

import numpy as np
import pytest

from experiments.alternative_descent import availability, report, test_report


def empty_run():
    shape = (2, 2, 1000, 5)
    data = {field: np.zeros(shape, dtype=bool) for field in ('exact', 'strict', 'shortest')}
    data['winner'] = np.ones(shape[:-1], dtype=np.int8)
    return report.Run({}, data)


def test_five_endpoints_do_not_mix_draws_budgets_or_rows():
    run = empty_run()
    exact, strict, official = (run.data[k] for k in ('exact', 'strict', 'shortest'))
    exact[:, :, :192, :] = True        # prior project rows
    exact[0, 0, 200, 1] = True         # half-budget endpoint
    exact[0, 1, 192, 1:3] = True       # winner exact, two exact starts
    exact[0, 1, 193, 2] = True         # winner a different strict route
    exact[0, 1, 194, 3:] = True        # winner official only
    exact[0, 1, 195, 4] = True         # winner fails both route checks
    strict[:] = exact
    strict[0, 1, [193, 196], 1] = True
    strict[0, 1, 197, 3] = True
    strict[0, 1, 198, 4] = True
    official[:] = strict
    official[0, 1, [194, 197], 1] = True
    group = availability.events([run], 336)
    assert group['exact_available'].shape == (1, 2, 808)
    assert not group['exact_available'][0, 1].any()
    assert not group['exact_available'][0, 0, 8]
    stats = availability.counts(group)
    counts = {name: x['count'] for name, x in stats['rates'].items()}
    assert counts == dict(exact_available=4, exact_selected=1, exact_passed_over=3,
                          strict_available=7, strict_selected=3, strict_passed_over=4,
                          other_strict_shortest=2, official_only=2, invalid_or_not_shortest=1611)
    assert stats['passed_over_given_available_percent']['exact'] == 75
    assert stats['selected_misses_by_exact_availability'] == {
        'other_strict_shortest': dict(exact_available=1, exact_absent=1),
        'official_only': dict(exact_available=1, exact_absent=1),
        'invalid_or_not_shortest': dict(exact_available=1, exact_absent=1610),
    }
    half = availability.events([run], 168)
    assert half['exact_selected'].sum() == 1
    assert not half['exact_passed_over'].any()


def test_no_qualifying_start_has_undefined_conditional_rate():
    out = availability.counts(availability.events([empty_run()], 336))
    assert out['passed_over_given_available_percent'] == {'exact': None, 'strict': None}
    assert out['rates']['invalid_or_not_shortest']['percent'] == 100
    json.dumps(out, allow_nan=False)


def test_transitions_match_release_by_draw_and_puzzle():
    base, fit = empty_run(), empty_run()
    # One occurrence of each possible state pair on draw 0. The untouched
    # release repeats for a second fit that exactly copies the release.
    for data, labels in [(base.data, np.repeat([0, 1, 2], 3)), (fit.data, np.tile([0, 1, 2], 3))]:
        for i, state in enumerate(labels):
            if state:
                data['exact'][0, 1, 192+i, 3-state] = True
        data['strict'][:] = data['shortest'][:] = data['exact']
    reference = availability.events([base], 336)
    arm = availability.events([fit, base], 336)
    table = availability.transitions(reference, arm, 'exact')
    assert table['passed_over'] == dict(absent=1, passed_over=4, selected=1)
    assert table['selected'] == dict(absent=1, passed_over=1, selected=4)
    assert sum(sum(row.values()) for row in table.values()) == 3232
    assert table['absent']['absent'] == 1+3+2*(1616-9)


def test_cli_pooled_and_fit_changes_use_paired_puzzle_effects(tmp_path, monkeypatch):
    for arm, seeds in report.SEEDS.items():
        for seed in seeds:
            test_report.save_job(tmp_path, arm, seed)
    test_report.save_job(tmp_path, 'opposed', 53, 'self')
    test_report.save_job(tmp_path, 'opposed', 17, recipe='d4')
    directory = tmp_path / 'original-opposed-17-full'
    archive = directory / 'outcomes.npz'
    with np.load(archive) as source:
        arrays = dict(source)
    for field in ('exact', 'strict', 'shortest'):
        arrays[field][:, 1, 400:480, 2] = True
    np.savez_compressed(archive, **arrays)
    path = directory / 'predict.json'
    meta = json.loads(path.read_text())
    meta['outcomes_sha'] = hashlib.sha256(archive.read_bytes()).hexdigest()
    path.write_text(json.dumps(meta))
    out = tmp_path / 'summary.json'
    monkeypatch.setattr(sys, 'argv', ['availability.py', str(tmp_path), '--out', str(out)])
    availability.main()
    result = json.loads(out.read_text())
    assert result['exploratory'] and result['puzzles'] == 808
    assert len(result['outcomes_sha']) == 6
    assert result['budgets']['168']['charged_steps'] == 840
    full = result['budgets']['336']
    assert full['charged_steps'] == 1680
    arm = full['arms']['opposed']
    assert arm['pooled']['rates']['exact_selected']['mean_per_draw'] == 40
    assert arm['pooled']['rates']['exact_available']['mean_per_draw'] == 80
    assert arm['fits']['17']['rates']['exact_passed_over']['count'] == 160
    assert arm['fits']['53']['rates']['exact_passed_over']['count'] == 0
    assert 'minus_released' not in full['arms']['released']['pooled']
    deltas = arm['pooled']['minus_released']['changes']
    assert deltas['exact_available']['delta_pp'] == pytest.approx(100*70/808)
    assert deltas['exact_passed_over']['delta_pp'] == pytest.approx(100*40/808)
    assert deltas['exact_selected']['delta_pp'] == pytest.approx(100*30/808)
    assert deltas['exact_passed_over']['arm_only'] == 160
    assert deltas['exact_passed_over']['released_only'] == 0
    effects = np.zeros((808, 1))
    effects[400-192:480-192] = .5
    expected = report.intervals(effects)[0]
    np.testing.assert_allclose(deltas['exact_passed_over']['ci95_pp'], expected)
    fit17 = arm['fits']['17']['minus_released']['changes']
    np.testing.assert_allclose(fit17['exact_passed_over']['ci95_pp'], 2*expected)
