"""Synthetic archives only. No weights, tasks, puzzle files or model calls."""
import json
import sys

import numpy as np
import pytest

from experiments.trajectory_reader import report


def arrays():
    n = report.N
    a = {name:np.zeros((n, 20), np.uint8) for name in report.METRICS}
    a['energy'] = np.zeros((n, 20), np.float32)
    for name in report.READERS:
        for metric in report.METRICS:
            a[f'{name}_{metric}'] = np.zeros((2, n), np.uint8)
    for name in (*report.TENTHS, 'serial', 'release', 'nine'):
        a[name+'_scores'] = np.zeros((2, n, 9 if name == 'nine' else 10), np.float32)
    return a


def archive(root, d, a):
    folder = root/str(90-d)  # Test that draw order comes from the manifest.
    folder.mkdir(exist_ok=True)
    file = folder/'groups.npz'
    np.savez_compressed(file, **a)
    m = dict(job=folder.name, rows=report.N, draw=report.DRAWS[d], seeds=list(report.SEEDS),
             groups_sha=report.digest(file), test_sha='test', fits={'rank': 'ema'}, code={'v':1})
    (folder/'score.json').write_text(json.dumps(m))


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    monkeypatch.setattr(report, 'N', 32)
    (tmp_path/'other').mkdir()
    (tmp_path/'other'/'train.json').write_text('{}')
    for d in range(2):
        a = arrays()
        # Positive rates differ across fit and draw. A single mixed-bank
        # success is shared across learner seeds and occurs on both draws.
        for i in range(2):
            for m in report.METRICS:
                a['time_'+m][i, :16+4*i+2*d] = 1
                a[m][31,14] = 1
        a['time_scores'][:, :, 9] = 1
        a['mixed_scores'][:, 31, 9] = 1
        archive(tmp_path, d, a)
    return tmp_path


def test_cli_paired_effects_and_gates(campaign, monkeypatch):
    out = campaign/'result.json'
    monkeypatch.setattr(sys, 'argv', ['report.py', str(campaign), '--out', str(out)])
    report.main()
    r = json.loads(out.read_text())
    assert r['decision'] == dict(passed=True, gates={x:True for x in report.RIVALS})
    assert len(r['decision']['gates']) == 7
    assert [job['draw'] for job in r['runs']] == [71317, 151931]
    a = r['primary']
    assert a['arms']['time']['solved_by_draw'] == {'31':[16,18], '79':[20,22]}
    assert a['arms']['time']['percent'] == 100*19/32
    assert a['arms']['serial_energy']['solved_by_draw'] == {'0':[0,0]}
    c = a['comparisons']['time_minus_mixed']
    assert (c['delta_pp'],c['pairs'],c['gains'],c['losses']) == (100*18/32,128,76,4)
    assert c['fits'][0]['gains_by_draw'] == [16,18] and c['fits'][1]['losses_by_draw'] == [1,1]
    assert a['comparisons']['time_minus_serial_energy']['fits'][0]['reference_seed'] == 0
    assert a['tenth']['time']['rescued_mazes'] == 22
    assert a['tenth']['time']['selected_when_absent'] == 76
    assert a['time_minus_mixed']['nine_absent'] == c
    assert a['time_minus_mixed']['nine_present']['delta_pp'] == 0
    assert r['secondary']['strict'] == a and r['secondary']['shortest']['arms'] == a['arms']
    # Directly resample one effect per layout, including reuse of each draw.
    delta = np.repeat([1,.75,.5,.25,0,-1], [16,2,2,2,9,1])
    ix = np.random.default_rng(271921).integers(32, size=(20000,32))
    np.testing.assert_allclose(c['ci95_pp'], 100*np.quantile(delta[ix].mean(1), [.025,.975]))


def test_replacement_reranking_and_absent_cases(campaign):
    for d in range(2):
        a = arrays()
        # 0 creates a strict route. 1 chooses the preferred shortest route.
        # 2 loses by replacing a correct pick. 3 helps by reranking alone.
        # 4 hurts by reranking. 5 rescues a missed answer that was available.
        a['time_exact'][:,[0,1,5,6]] = 1
        a['time_scores'][:,[0,1,2,5],9] = 2
        a['time_scores'][:,[3,4],1] = 1
        a['exact'][[2,3,4,5],[0,1,0,2]] = 1
        a['strict'][1,10] = 1
        a['shortest'][7,0] = 1
        for prefix in ('','time_'):
            a[prefix+'strict'] |= a[prefix+'exact']
            a[prefix+'shortest'] |= a[prefix+'strict']
        # Row 6 has the right tenth guess. A tie must favor the first guess.
        archive(campaign, d, a)
    result = report.report(campaign)
    p = result['primary']
    m = p['tenth']['time']
    assert (m['supplied_when_absent'], m['selected_when_absent']) == (12,8)
    assert m['selected_without_strict_in_nine'] == 4 and m['rescued_mazes'] == 2
    assert m['gained_when_available'] == m['lost_to_tenth'] == 4
    assert m['lost_when_nine_alone_correct'] == 8
    assert m['tenth_selected'] == 16 and m['tenth_correct'] == 16
    c = p['comparisons']
    assert c['time_minus_time_forbidden']['gains'] == 12
    assert c['time_minus_time_forbidden']['losses'] == 4
    assert c['time_forbidden_minus_nine']['gains'] == c['time_forbidden_minus_nine']['losses'] == 4
    assert result['secondary']['strict']['tenth']['time']['selected_when_absent'] == 4
    assert result['secondary']['shortest']['arms']['nine']['mean_solved'] == 3
    assert sum(v['delta_pp'] for v in p['time_minus_mixed'].values()) == c['time_minus_mixed']['delta_pp']


def test_frozen_slots_score_order_and_energy_ties(campaign):
    for d in range(2):
        a = arrays()
        for m in report.METRICS:
            a[m][[0,1,2,3],[7,19,10,13]] = 1
        a['energy'][0,7] = a['energy'][1,19] = -1
        a['serial_scores'][:,0,7] = a['release_scores'][:,1,9] = 1
        a['nine_scores'][:,2,5] = a['nine_scores'][:,3,8] = 1
        archive(campaign,d,a)
    data, _, _ = report.read_jobs(campaign)
    choices, _, _, _ = report.policies(data,'exact')
    assert choices['nine'][0,0,:4].tolist() == [0,0,1,1]
    for name in ('serial','serial_energy'):
        assert choices[name][0,0,:4].tolist() == [1,0,0,0]
    for name in ('release','release_energy'):
        assert choices[name][0,0,:4].tolist() == [0,1,1,0]
    assert not choices['serial_energy5'].any()
    assert choices['release_energy5'][0,0,:4].tolist() == [0,0,1,0]


def test_gate_requires_all_seven_and_two_strictly_positive_seeds():
    good = dict(ci95_pp=[.1,.4], fits=[dict(delta_pp=.2),dict(delta_pp=.3)])
    for name in report.RIVALS:
        for bad in (dict(good, ci95_pp=[0.,.4]),
                    dict(good, fits=[dict(delta_pp=.4),dict(delta_pp=0.)])):
            c = {'time_minus_'+k:good if k != name else bad for k in report.RIVALS}
            result = report.decide(c)
            assert not result['passed'] and not result['gates'][name]


def test_shared_bootstrap_with_repeated_profiles():
    profiles = np.random.default_rng(31).integers(-4,5,(6,5))/4
    vectors = np.repeat(profiles, [2,3,1,9,8,2], axis=0)
    ix = np.random.default_rng(271921).integers(25, size=(1031,25))
    direct = 100*np.quantile(vectors[ix].mean(1), [.025,.975], axis=0).T
    np.testing.assert_allclose(report.intervals(vectors,1031), direct)


@pytest.mark.parametrize('field,value', [
    ('test_sha','other'), ('fits',{'rank':'other'}), ('code',{'v':0}),
    ('groups_sha','wrong'), ('draw',71317), ('rows',31), ('seeds',[79,31]), ('job','90')])
def test_bad_provenance(campaign, field, value):
    path = campaign/'89'/'score.json'
    path.write_text(json.dumps({**json.loads(path.read_text()), field:value}))
    with pytest.raises(ValueError):
        report.read_jobs(campaign)


def test_missing_draw(tmp_path):
    with pytest.raises(ValueError,match='Two distinct'):
        report.read_jobs(tmp_path)


@pytest.mark.parametrize('field,value,message', [
    ('time_exact',2,'nonbinary'), ('exact',1,'inconsistent'), ('blind_strict',1,'inconsistent'),
    ('energy',np.nan,'nonfinite'), ('shuffle_scores',np.inf,'nonfinite')])
def test_bad_archive(campaign, field, value, message):
    a = arrays()
    a[field].flat[0] = value
    archive(campaign,1,a)
    with pytest.raises(ValueError,match=message):
        report.read_jobs(campaign)



def test_shape_and_precision_checks(campaign):
    for field, malformed in [('nine_scores', (2, 32, 10)), ('last_exact', (32, 2))]:
        a = arrays()
        a[field] = np.zeros(malformed, dtype=a[field].dtype)
        archive(campaign, 0, a)
        with pytest.raises(ValueError, match='shape or dtype'):
            report.read_jobs(campaign)
    a = arrays()
    a['mixed_scores'] = a['mixed_scores'].astype(np.float16)
    archive(campaign, 0, a)
    with pytest.raises(ValueError, match='shape or dtype'):
        report.read_jobs(campaign)
