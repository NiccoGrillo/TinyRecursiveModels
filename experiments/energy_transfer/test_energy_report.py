"""Synthetic candidate flags and scores only. No puzzles, weights or model calls."""
import json
import sys

import numpy as np
import pytest

from experiments.energy_transfer import report


def arrays(shard):
    n = report.N
    flags = np.zeros((n, 3, 5), np.uint8)
    flags[0, 0, 0] = 1
    flags[1:, 0, 1] = 1
    flags[1:-1, 0, 2] = 1
    flags[1:, 1, 1] = 1
    flags[0, 1, 2] = 1
    flags[:, 2, 0] = 1
    flags[shard+1:, 2, 2] = 1
    a = {m: flags.copy() for m in report.METRICS}
    a['exact'][:, 0, 2] = 0
    a['shortest'][:, 2, 2] = 1
    # Each scorer favors its own index on every generator. On generator
    # zero the release ties all starts and must take the first.
    energy = np.zeros((n, 3, 3, 5), np.float32)
    for i in range(3):
        energy[:, :, i, i] = -1
    energy[:, 0, 0] = 0
    confidence = np.zeros((n, 3, 5), np.float32)
    confidence[:, 0, 1:3] = 1
    return dict(a, energy=energy, confidence=confidence)


def archive(root, shard, data, /, **changes):
    folder = root/str(90-shard)  # Deliberately reverse lexical order.
    folder.mkdir(exist_ok=True)
    path = folder/'groups.npz'
    np.savez_compressed(path, **data)
    m = dict(job=folder.name, shard=shard, first=shard*report.N, rows=report.N,
             seeds=[0, 17, 53], groups_sha=report.digest(path), test_sha='test',
             train_sha='train', code={'solver': 'v1'}, ema_sha=['release', 'fit17', 'fit53'])
    (folder/'score.json').write_text(json.dumps({**m, **changes}))


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    monkeypatch.setattr(report, 'N', 8)
    for shard in range(5):
        archive(tmp_path, shard, arrays(shard))
    return tmp_path


def test_cli_and_direct_paired_bootstrap(campaign, monkeypatch):
    out = campaign/'result.json'
    monkeypatch.setattr(sys, 'argv', ['report.py', str(campaign), '--out', str(out)])
    report.main()
    result = json.loads(out.read_text())
    assert [r['shard'] for r in result['runs']] == list(range(5))
    assert result['decision'] == dict(replication_passed=True, transfer_tested=True, transfer_passed=True)
    primary = result['primary']
    effect = primary['comparisons']['native_minus_release']
    assert (effect['pairs'], effect['gains'], effect['losses']) == (80, 60, 10)
    assert (effect['layouts'], effect['layout_gains'], effect['layout_losses']) == (40, 35, 5)
    assert [x['gains'] for x in effect['fits']] == [35, 25]
    assert [x['seed'] for x in effect['fits']] == [17, 53]
    assert [x['reference_seed'] for x in effect['fits']] == [0, 0]
    # Independent uncompressed layout bootstrap. The two fits lose on the
    # same layouts and share the same release. The second varies by shard.
    ix = np.random.default_rng(681921).integers(40, size=(20000, 40))
    d17 = np.tile([-1]+[1]*7, 5)
    d53 = np.concatenate([[-1]+[0]*i+[1]*(7-i) for i in range(5)])
    for d, row in zip([(d17+d53)/2, d17, d53], [effect, *effect['fits']]):
        assert row['delta_pp'] == 100*d.mean()
        np.testing.assert_allclose(row['ci95_pp'], 100*np.quantile(d[ix].mean(1), [.025, .975]))
    transfer = primary['comparisons']['release_by_plain_minus_release']
    swapped = (d17+np.tile([-1]+[1]*6+[0], 5))/2
    np.testing.assert_allclose(transfer['ci95_pp'], 100*np.quantile(swapped[ix].mean(1), [.025, .975]))
    diag = primary['native_minus_release_diagnostics']
    assert diag['available']['delta_pp']-diag['passed_over']['delta_pp'] == effect['delta_pp']
    assert diag['single']['pairs'] == 400
    assert diag['single']['layouts'] == 40


def test_fixed_generator_swaps_ties_and_metrics(campaign, monkeypatch):
    monkeypatch.setattr(report, 'RESAMPLES', 100)
    result = report.report(campaign)
    arms = result['primary']['arms']
    assert arms['release']['solved'] == 5
    assert arms['release']['per_start_percent'] == [12.5, 87.5, 75, 0, 0]
    assert arms['release']['single_percent'] == 35
    assert arms['release']['first_percent'] == 12.5
    assert arms['release_by_confidence']['solved'] == 35
    assert arms['release_by_plain']['solved'] == 65
    assert arms['release_by_plain']['passed_over'] == 15
    assert arms['release_by_plain']['available'] == 80
    assert arms['plain_by_other']['solved'] == 5
    assert [f['scorer_seed'] for f in arms['plain_by_other']['fits']] == [53, 17]
    assert [f['generator_seed'] for f in arms['plain_by_other']['fits']] == [17, 53]
    for name in ('plain_by_release', 'plain_by_confidence'):
        assert [f['solved'] for f in arms[name]['fits']] == [0, 40]
        assert [f['passed_over'] for f in arms[name]['fits']] == [40, 0]
    for arm in arms.values():
        assert arm['solved'] + arm['passed_over'] == arm['available']
        for fit in arm['fits']:
            assert fit['solved'] + fit['passed_over'] == fit['available']
    assert result['secondary']['exact']['arms']['release_by_plain']['solved'] == 35
    assert result['secondary']['shortest']['arms']['native']['solved'] == 75
    assert result['primary']['comparisons']['native_minus_plain_by_release']['delta_pp'] == 25


def test_hierarchical_gates_require_strict_positivity():
    def effect(low=1, second=2):
        return dict(ci95_pp=[low, 3], fits=[dict(delta_pp=2), dict(delta_pp=second)])

    for failed in (effect(low=0), effect(second=0), effect(second=-0.1)):
        closed = report.decision(dict(native_minus_release=failed, release_by_plain_minus_release=effect()))
        assert closed == dict(replication_passed=False, transfer_tested=False, transfer_passed=None)
        opened = report.decision(dict(native_minus_release=effect(), release_by_plain_minus_release=failed))
        assert opened == dict(replication_passed=True, transfer_tested=True, transfer_passed=False)


def test_positive_swap_is_descriptive_after_replication_miss(campaign, monkeypatch):
    monkeypatch.setattr(report, 'RESAMPLES', 1000)
    for shard in range(5):
        data = arrays(shard)
        # Seed 17 now always fails, while the two swapped scorers still win.
        for key in report.METRICS:
            data[key][:, 1, 1] = 0
        archive(campaign, shard, data)
    result = report.report(campaign)
    assert result['decision'] == dict(replication_passed=False, transfer_tested=False, transfer_passed=None)
    assert result['primary']['comparisons']['release_by_plain_minus_release']['ci95_pp'][0] > 0


@pytest.mark.parametrize('changes', [
    dict(shard=0, first=0), dict(shard=7), dict(first=0), dict(job='wrong'),
    dict(rows=7), dict(seeds=[0, 53, 17]), dict(code={'solver': 'v2'}),
    dict(train_sha='wrong'), dict(test_sha='wrong'), dict(groups_sha='wrong'),
    dict(ema_sha=['release', 'fit53', 'fit17']), dict(ema_sha=[]),
])
def test_reject_inconsistent_manifests(campaign, changes):
    archive(campaign, 1, arrays(1), **changes)
    with pytest.raises(ValueError):
        report.read_jobs(campaign)


def test_reject_missing_shard(campaign):
    (campaign/'90'/'score.json').unlink()
    with pytest.raises(ValueError, match='complete score jobs'):
        report.read_jobs(campaign)


@pytest.mark.parametrize('key, value', [
    ('energy', np.nan), ('confidence', np.inf), ('exact', 2),
    ('exact', 1), ('strict', 1), ('shortest', 0),
])
def test_reject_bad_scores_or_inconsistent_flags(campaign, key, value):
    data = arrays(1)
    data[key].fill(value)
    archive(campaign, 1, data)
    with pytest.raises(ValueError):
        report.read_jobs(campaign)


@pytest.mark.parametrize('key', ['strict', 'energy', 'confidence'])
def test_reject_bad_shape_dtype_or_missing_array(campaign, key):
    data = arrays(1)
    for invalid in [data[key][..., :-1], data[key].astype(np.float64), None]:
        if invalid is None:
            data.pop(key)
        else:
            data[key] = invalid
        archive(campaign, 1, data)
        with pytest.raises(ValueError, match=key):
            report.read_jobs(campaign)
