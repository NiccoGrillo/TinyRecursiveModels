"""Synthetic transfer archives only. No puzzles, weights or model imports."""
import json
import sys

import numpy as np
import pytest

from experiments.maze_transfer import report


def job(root, flags, recipe, seed, extra):
    directory = root / f'{recipe}-{seed}'
    directory.mkdir()
    shape = (2, 1, report.N, 5)
    bits = np.zeros(shape, dtype=bool)
    for draw, advantage in enumerate(extra):
        bits[draw, 0, :1000+advantage, 1] = True
    bits[:, 0, 2000:2100, 2] = True
    strict = bits.copy()
    strict[:, 0, 2200:2250, 1] = True
    energy = np.ones(shape, dtype=np.float32)
    energy[..., 1:3] = 0  # ties within a draw and across the two draws
    archive = directory / 'outcomes.npz'
    np.savez_compressed(archive, exact=bits, strict=strict, shortest=strict, energy=energy,
                        winner=energy.argmin(axis=-1).astype(np.int8))
    meta = dict(job=directory.name, recipe=recipe, seed=seed, mode='full',
                arm='released' if seed == 0 else 'serial', model=str(directory.name),
                budgets=[168], draw_seeds=[61303, 77641], batch=20, rows=12800, starts=5,
                seconds_by_budget=[102], core_seconds=[[50], [50]], selector_seconds=[[1], [1]],
                elapsed_seconds=110, warmup_seconds=1, peak_bytes=10, test_sha='test', train_sha='train',
                schedule_sha=str(seed), unique_sha=report.digest(flags), outcomes_sha=report.digest(archive),
                release_sha='base', ema_sha='base' if seed == 0 else directory.name,
                scorer_sha='score', rng='draws', code={'predict.py': 'code'})
    (directory / 'predict.json').write_text(json.dumps(meta))


@pytest.fixture
def campaign(tmp_path):
    flags = tmp_path / 'UNIQUE'
    flags.write_text('0\n' * 12800)
    job(tmp_path, flags, 'released', 0, (0, 0))
    job(tmp_path, flags, 'original', 17, (700, 400))
    job(tmp_path, flags, 'original', 53, (300, 200))
    job(tmp_path, flags, 'plain', 17, (250, 100))
    job(tmp_path, flags, 'plain', 53, (50, 100))
    return tmp_path, flags


def test_cli_complete_replay_and_empty_stratum(campaign, monkeypatch):
    root, flags = campaign
    out = root / 'summary.json'
    monkeypatch.setattr(sys, 'argv', ['report.py', str(root), str(flags), '--out', str(out)])
    report.main()
    result = json.loads(out.read_text())
    primary = result['primary']
    assert primary['puzzles'] == 12800
    assert primary['arms']['original']['mean_solved'] == 1400
    assert primary['arms']['plain']['mean_solved'] == 1125
    effects = primary['comparisons']
    assert effects['original_minus_released']['delta_pp'] == pytest.approx(100*400/12800)
    assert effects['original_minus_released']['pairs'] == 4*12800
    assert effects['original_minus_released']['fits'][0]['gains_by_draw'] == [700, 400]
    assert effects['original_minus_released']['fits'][1]['reference_seed'] == 0
    assert effects['original_minus_plain']['fits'][1]['reference_seed'] == 53
    assert effects['original_minus_plain']['fits'][1]['gains_by_draw'] == [250, 100]
    assert effects['plain_minus_released']['gains'] == 500
    assert result['decision'] == dict(replication_passed=True, prefix_tested=True, prefix_passed=True)
    assert result['strata']['unique'] is None and result['strata']['ties']['exact'] == primary
    secondary = result['secondary']
    for metric, mean_solved in [('strict', 1450), ('exact_available', 1500),
                                ('exact_passed_over', 100), ('strict_passed_over', 100),
                                ('exact_single', 0), ('exact_all_starts', 300), ('exact_ten', 1500)]:
        assert secondary[metric]['arms']['original']['mean_solved'] == mean_solved
    assert result['charged_steps'] == 840 and result['endpoint_energies'] == 5
    assert all(row['ms_per_maze'] == pytest.approx(102000/25600) for row in result['runs'])


def test_puzzle_bootstrap_matches_direct_resampling():
    effects = np.random.default_rng(42).integers(-4, 5, size=(31, 6))/4
    idx = np.random.default_rng(201212).integers(31, size=(953, 31))
    direct = 100 * np.quantile(effects[idx].mean(axis=1), [.025, .975], axis=0).T
    np.testing.assert_allclose(report.intervals(effects, 953), direct)


def test_both_fits_and_lower_bound_required_at_each_gate():
    good = dict(ci95_pp=[.1, 1.2], fits=[dict(delta_pp=.3), dict(delta_pp=1.)])
    for failed in [dict(good, ci95_pp=[0., .9]),
                   dict(good, fits=[dict(delta_pp=0.), dict(delta_pp=1.)])]:
        one = report.decision(dict(original_minus_released=failed, original_minus_plain=good))
        assert one == dict(replication_passed=False, prefix_tested=False, prefix_passed=None)
        two = report.decision(dict(original_minus_released=good, original_minus_plain=failed))
        assert two == dict(replication_passed=True, prefix_tested=True, prefix_passed=False)


def test_unique_stratum_and_unequal_draw_average(campaign):
    root, flags = campaign
    jobs, unique, *_ = report.read_jobs(root, flags)
    unique[1000:1600] = True
    pending = []
    subset = report.endpoint(jobs, 'exact', unique, pending)
    assert subset['puzzles'] == 600
    assert subset['arms']['original']['solved_by_draw']['17'] == [600, 400]
    np.testing.assert_equal(pending[0][0], np.repeat([1., .75, .5, .25], [200, 100, 100, 200]))


@pytest.mark.parametrize(('field', 'value', 'error'), [
    ('unique_sha', 'unpaired', 'unique_sha'), ('test_sha', 'other', 'different data'),
    ('outcomes_sha', 'bad', 'outcome digest'), ('seconds_by_budget', [200], 'timings'),
    ('schedule_sha', 'wrong', 'schedules'), ('draw_seeds', [77641, 61303], 'draw_seeds'),
])
def test_unpaired_or_malformed_metadata_rejected(campaign, field, value, error):
    root, flags = campaign
    path = root / 'plain-17' / 'predict.json'
    path.write_text(json.dumps({**json.loads(path.read_text()), field: value}))
    with pytest.raises(ValueError, match=error):
        report.read_jobs(root, flags)


def test_bad_flags_and_wrong_tie_break_rejected(campaign):
    root, flags = campaign
    flags.write_text('1\n' * 12799 + '2\n')
    with pytest.raises(ValueError, match='uniqueness'):
        report.read_flags(flags)
    flags.write_text('0\n' * 12800)
    path = root / 'original-17' / 'outcomes.npz'
    with np.load(path) as a:
        arrays = dict(a)
    arrays['winner'][1, 0, -1] = 2
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match='first minimum'):
        report.outcomes(path, dict(outcomes_sha=report.digest(path)), report.read_flags(flags))
