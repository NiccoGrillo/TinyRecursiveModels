"""Synthetic, offline checks of the locked paired Maze report."""
import hashlib
import json
import sys

import numpy as np
import pytest

from experiments.alternative_descent import report


def save_job(root, arm, seed, mode='full', recipe='original', fallback=False):
    directory = root / f'{recipe}-{arm}-{seed}-{mode}'
    directory.mkdir()
    shape = (2, 2, 1000, 5)
    bits = np.zeros(shape, dtype=bool)
    branch = arm in ('opposed', 'width')
    wrong = np.full(shape, 0 if branch else -1, dtype=np.int8)
    energy = np.ones(shape, dtype=np.float32)
    energy[..., 1:3] = 0  # ties go to start one
    if arm == 'opposed' and mode == 'full':
        bits[:, 1, :192, 1] = True
        bits[0, 1, 192:272 if seed == 17 else 212, 1] = True
        bits[1, 1, 192:232 if seed == 17 else 212, 1] = True
        bits[:, 0, 192:195, 1] = True
        wrong[:, 1, [192, 193, 194, 296], 1] = 1
    elif arm == 'opposed' and mode == 'self':
        # Winner switched. Self solves 192 and 296 as a policy, but only
        # solves 193 if forced to use the intact policy's start one.
        energy[..., 0] = -1
        bits[:, 1, [192, 296], 0] = True
        bits[:, 1, 193, 1] = True
    elif arm == 'width':
        start = 268 if seed == 17 else 278
        bits[:, 1, start:start+10, 1] = True
    elif arm == 'serial':
        bits[:, 1, 192:212, 1] = True
    elif arm == 'released':
        bits[:, 1, 192:202, 1] = True
    shortest = bits.copy()
    shortest[:, 1, 340:344, 1] = True
    path = directory / ('predictions.npz' if fallback else 'outcomes.npz')
    np.savez_compressed(path, exact=bits, strict=bits, shortest=shortest, all_wrong=wrong,
                        energy=energy, winner=energy.argmin(axis=-1).astype(np.int8))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    meta = dict(arm=arm, seed=seed, mode=mode, model=f'{arm}-{seed}',
                recipe='released' if arm == 'released' else recipe,
                draw_seeds=[12341, 57251], budgets=[168, 336], seconds_by_budget=[10., 20.],
                starts=5, rows=1000, batch=20, job=directory.name, elapsed_seconds=25., warmup_seconds=1.,
                rng='synthetic', train_sha='train', release_sha='release', scorer_sha='scorer',
                core_seconds=[[4., 9.], [4., 9.]], selector_seconds=[[1., 1.], [1., 1.]],
                peak_bytes=123, test_sha='common', ema_sha=f'{recipe}-{arm}-{seed}',
                schedule_sha=str(seed), code={f: 'common' for f in ('predict.py', 'descent.py', 'backbone.py')},
                predictions_sha=digest, outcomes_sha=digest)
    (directory / 'predict.json').write_text(json.dumps(meta))
    return directory


@pytest.fixture
def campaign(tmp_path):
    for arm, seeds in report.SEEDS.items():
        for seed in seeds:
            save_job(tmp_path, arm, seed, fallback=arm == 'released')
    return tmp_path


def test_common_resamples_equal_direct_indexing():
    v = np.random.default_rng(42).integers(-4, 5, size=(31, 5)) / 4
    indices = np.random.default_rng(19261).integers(31, size=(1523, 31))
    expected = 100 * np.percentile(v[indices].mean(axis=1), [2.5, 97.5], axis=0).T
    np.testing.assert_allclose(report.intervals(v, 1523), expected)


def test_complete_primary_without_interventions(campaign):
    save_job(campaign, 'opposed', 17, recipe='d4')
    result = report.report(campaign)
    json.dumps(result, allow_nan=False)
    primary = result['primary']
    assert primary['puzzles'] == 808 and primary['positive_lower_bounds']
    assert primary['arms']['opposed']['mean_solved'] == 40
    assert primary['arms']['opposed']['solved_by_draw'] == {'17': [80, 40], '53': [20, 20]}
    width = primary['opposed_minus']['width']
    assert width['delta_pp'] == pytest.approx(100 * 30/808)
    assert width['pairs'] == 4*808 and width['net'] == 120
    assert width['fits'][0]['gains_by_draw'] == [76, 40]
    assert width['fits'][0]['losses_by_draw'] == [6, 10]
    assert width['fits'][1]['reference_seed'] == 53
    serial = primary['opposed_minus']['serial']
    assert serial['delta_pp'] == pytest.approx(100 * 20/808)
    assert serial['fits'][1]['reference_seed'] == 17
    assert serial['fits'][1]['ci95_pp'] == [0, 0]
    assert primary['opposed_minus']['released']['gains'] == 120
    for key, solved in [('single', 0), ('half', 3), ('retrospective', 232),
                        ('shortest', 44), ('strict', 40)]:
        assert result['secondary'][key]['arms']['opposed']['mean_solved'] == solved
    assert len(result['interventions']['missing']) == 8
    assert not result['interventions']['full_minus_replay']
    opposed, released = [next(run for run in result['runs'] if run['arm'] == arm)
                         for arm in ('opposed', 'released')]
    assert opposed['five_start_points'][1]['charged_steps'] == 1680
    assert opposed['five_start_points'][1]['sequential_steps_per_start'] == 272
    assert opposed['five_start_points'][1]['ms_per_puzzle'] == 10
    assert opposed['five_start_points'][1]['selector_seconds'] == 2
    assert released['five_start_points'][0]['sequential_steps_per_start'] == 168
    assert released['five_start_points'][1]['exchanges'] == 0


def test_replay_does_not_confuse_winner_changes_with_matched_rescues(campaign):
    for mode in report.MODES:
        save_job(campaign, 'opposed', 17, mode)
    jobs = report.load_jobs(campaign, 'original')
    out = report.interventions(jobs, [])
    assert out['missing'] == [[m, 53] for m in report.MODES]
    pair = out['full_minus_replay']['self']['336']
    assert (pair['gains'], pair['losses'], pair['net']) == (118, 2, 116)
    audit = pair['prewrite_by_seed']['17']
    assert audit['winner_changes'] == 1616
    assert audit['selected'] == dict(pairs=1616, all_wrong=8, full_solved_after_all_wrong=6,
                                     gains=118, losses=2,
                                     gains_after_all_wrong=4, losses_after_all_wrong=2,
                                     net_after_all_wrong=2)
    assert audit['fixed_full_winner']['losses_after_all_wrong'] == 0
    assert audit['all_starts']['pairs'] == 808*2*5
    assert audit['gains_after_all_wrong_with_both_replays_failing'] == 2
    assert audit['first_examples'] == [dict(draw=d, row=194, start=1) for d in report.DRAWS]
    assert audit['first_policy_losses'] == [dict(draw=d, row=296, start=1) for d in report.DRAWS]


def test_cli_tie_with_one_control_fails_intersection(campaign, monkeypatch):
    for seed in report.SEEDS['opposed']:
        width = campaign / f'original-width-{seed}-full'
        opposed = campaign / f'original-opposed-{seed}-full'
        payload = (opposed / 'outcomes.npz').read_bytes()
        (width / 'outcomes.npz').write_bytes(payload)
        path = width / 'predict.json'
        meta = json.loads(path.read_text())
        meta['outcomes_sha'] = hashlib.sha256(payload).hexdigest()
        path.write_text(json.dumps(meta))
    out = campaign / 'summary.json'
    monkeypatch.setattr(sys, 'argv', ['report.py', str(campaign), '--out', str(out)])
    report.main()
    result = json.loads(out.read_text())['primary']
    assert result['opposed_minus']['width']['ci95_pp'] == [0, 0]
    assert result['opposed_minus']['released']['ci95_pp'][0] > 0
    assert result['opposed_minus']['serial']['ci95_pp'][0] > 0
    assert not result['positive_lower_bounds']


@pytest.mark.parametrize(('key', 'bad', 'error'), [
    ('test_sha', 'unpaired', 'test_sha'), ('ema_sha', 'other-fit', 'weights'),
    ('schedule_sha', 'unpaired', 'schedule'), ('draw_seeds', [57251, 12341], 'draws'),
    ('outcomes_sha', 'bad-digest', 'SHA-256'), ('code', {'predict.py': 'new'}, 'predict.py'),
    ('batch', 10, 'batch size'), ('seconds_by_budget', [10., 24.], 'timing breakdown'),
])
def test_mismatched_metadata_fails(campaign, key, bad, error):
    path = save_job(campaign, 'opposed', 53, 'self') / 'predict.json'
    path.write_text(json.dumps({**json.loads(path.read_text()), key: bad}))
    with pytest.raises(ValueError, match=error):
        report.load_jobs(campaign, 'original')


def test_missing_and_duplicate_jobs_rejected(campaign):
    with pytest.raises(ValueError, match='Missing full runs'):
        report.load_jobs(campaign, 'd4')
    nested = campaign / 'duplicate'
    nested.mkdir()
    save_job(nested, 'opposed', 17)
    with pytest.raises(ValueError, match='duplicate'):
        report.load_jobs(campaign, 'original')


def test_d4_and_width_replay_share_one_release(campaign):
    for arm, seeds in report.SEEDS.items():
        if arm != 'released':
            for seed in seeds:
                save_job(campaign, arm, seed, recipe='d4')
    save_job(campaign, 'width', 53, 'self', recipe='d4')
    result = report.report(campaign, 'd4')
    assert result['recipe'] == 'd4' and not result['decisive']
    assert len(result['runs']) == 7
    assert not result['interventions']['full_minus_replay']
    replay = result['interventions']['width']['full_minus_replay']['self']['336']
    assert replay['pairs'] == 1616 and replay['fits'][0]['seed'] == 53


def test_wrong_tie_break_rejected_even_with_matching_hash(tmp_path):
    directory = save_job(tmp_path, 'opposed', 17)
    path = directory / 'outcomes.npz'
    with np.load(path) as arrays:
        data = dict(arrays)
    data['winner'][0, 1, 999] = 2
    np.savez_compressed(path, **data)
    meta = json.loads((directory / 'predict.json').read_text())
    meta['outcomes_sha'] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='first minimum'):
        report.load_arrays(directory, meta)
