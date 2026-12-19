"""Synthetic log replay. Requires no checkpoint, training file or GPU."""
import json

import pytest

from experiments.alternative_descent import training_history as history


def fake_rows(seed, recovery):
    rows = []
    prev_step = prev_reset = 0
    for step, resets, work in history.clock(seed):
        size = step - prev_step
        fresh = resets-prev_reset
        carry = 24*size-fresh
        transformed = fresh//4 if recovery else 0
        # A nonstationary first window catches an unweighted mean of 1, 9 and 90.
        nll = {1: .6, 10: .4}.get(step, .1)
        solved = 0 if step == 1 else fresh-transformed
        row = dict(step=step, rounds=size, seconds=step*.4, episodes=resets, depth_work=work,
                   peak_bytes=10, nll=nll, exact=solved/(size*24), loss=nll+.05,
                   ramp=.1, convergence=0, guide=0)
        if recovery:
            row['strata'] = [[solved, fresh-transformed], [0, transformed], [0, carry]]
        rows.append(row)
        prev_step, prev_reset = step, resets
    return rows


@pytest.fixture
def jobs(tmp_path):
    for name in ('manifest', 'recovery'):
        spec = json.loads((history.HERE/'evidence'/f'{name}.json').read_text())
        for jid, fit in spec['fits'].items():
            path = tmp_path/jid
            path.mkdir()
            seed = fit['seed']
            rows = fake_rows(seed, name == 'recovery')
            done = dict(arm=fit['arm'], seed=seed, steps=8000, seconds=3201,
                        work=rows[-1]['depth_work'], episodes=rows[-1]['episodes'],
                        schedule_sha=f'{seed:064x}', ema_sha=f'{int(jid):064x}')
            (path/'config.json').write_text(json.dumps({**spec['common'], **fit}))
            (path/'environment.json').write_text(json.dumps(dict(gpu='GH200', seed=seed)))
            (path/'done.json').write_text(json.dumps(done))
            (path/'train.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    return tmp_path


def test_paired_history(jobs):
    result = history.history(jobs)
    protocols = result['protocols']
    for p in protocols.values():
        assert p['work'] == 35631936 and p['seconds'] == 16005
        assert len(p['jobs']) == 5
    assert len(result['paired_changes']) == 5
    first = protocols['initial']['jobs']['9630925']
    new = protocols['recovery']['jobs']['9632856']
    assert len(new['curve']) == 80
    assert first['summary']['early']['nll'] == pytest.approx((.6+9*.4+90*.1)/100)
    assert first['summary']['early']['exact'] == pytest.approx((1272-24)/2400)
    assert 'strata' not in first['summary']['early']
    assert new['summary']['early']['strata'] == {
        'native': [936, 954], 'transformed': [0, 318], 'carry': [0, 1128]}
    assert new['summary']['middle']['start'] == 3901
    assert new['summary']['late']['end'] == 8000
    assert new['summary']['all']['segments'] == 192000
    matched = next(m for m in result['paired_changes'] if m['recovery'] == '9632856')
    assert matched['initial'] == '9630925'
    assert matched['recovery_minus_initial']['early']['exact_points'] == pytest.approx(-13)


def test_interim_requires_explicit_opt_in(jobs):
    (jobs/'9632860'/'done.json').unlink()
    with pytest.raises(ValueError, match='9632860'):
        history.history(jobs)
    result = history.history(jobs, initial_only=True)
    assert list(result['protocols']) == ['initial'] and not result['paired_changes']


@pytest.mark.parametrize('file,field,value,reason', [
    ('config.json', 'curriculum', 'rotated', 'config differs'),
    ('environment.json', 'seed', 53, 'environment mismatch'),
    ('done.json', 'steps', 7000, 'incomplete'),
    ('done.json', 'work', 0, 'final counters'),
    ('done.json', 'schedule_sha', 'a'*64, 'unpaired schedule'),
    ('done.json', 'ema_sha', 'X', 'invalid ema_sha'),
])
def test_tampered_pair_fails(jobs, file, field, value, reason):
    path = jobs/'9632856'/file
    entry = json.loads(path.read_text())
    entry[field] = value
    path.write_text(json.dumps(entry))
    with pytest.raises(ValueError, match=reason):
        history.history(jobs)


@pytest.mark.parametrize('field,value,reason', [
    ('rounds', 99, 'log gap'), ('nll', float('nan'), 'invalid metric'),
    ('loss', 0., 'loss decomposition'), ('depth_work', 1032, 'work mismatch'),
    ('strata', [[1, 1], [1, 1], [1, 1]], 'inconsistent strata'),
    ('exact', .0511, 'invalid exact count'),
])
def test_inconsistent_rows_fail(field, value, reason):
    rows = fake_rows(17, True)
    rows[-1][field] = value
    with pytest.raises(ValueError, match=reason):
        history.validate_rows(rows, 17, True)
