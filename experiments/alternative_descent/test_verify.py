import importlib
from pathlib import Path
import pytest


def module():
    return importlib.import_module('experiments.alternative_descent.verify')


def test_compute_checks(tmp_path):
    verify = module()
    rows = [f'{n}|COMPLETED|0:0|3|2026-12-19T15:00:00|2026-12-19T15:00:02|2026-12-19T15:00:05|90|gres/gpu=1'
            for n in range(6)]
    path = tmp_path/'ledger'
    path.write_text('\n'.join(rows[:5]))
    stages = {str(n):'inference' for n in range(5)}
    report = verify.accounting(path,stages)
    assert report['max_outstanding']==5 and report['gpu_seconds']==15
    with pytest.raises(ValueError):
        verify.accounting(path,{'1':'inference'})
    with pytest.raises(ValueError):
        path.write_text('\n'.join(rows))
        verify.accounting(path,{**stages,'5':'inference'})
    with pytest.raises(ValueError):
        path.write_text(rows[0].replace('gpu=1','gpu=2'))
        verify.accounting(path,{'0':'inference'})


def test_matrix():
    verify = module()
    matrix = verify.matrix(list('abcde'),list('12345'))
    assert len(set(matrix))==len(matrix)==27
    assert sum(mode=='full' for m,mode in matrix)==11
    assert all((m,mode) in matrix for m in 'bd24'
               for mode in ('displace','self','remove_a','remove_b'))


def test_replay_if_collected():
    verify = module()
    if not (verify.ROOT/'accounting.json').exists():
        pytest.skip('waiting for the final scoring artifact')
    verify.replay()
