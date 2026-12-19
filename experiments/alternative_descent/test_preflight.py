"""Offline provenance and GPU audit checks. No model or private inputs."""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).parent
META = json.loads((HERE/'evidence'/'manifest.json').read_text())
RECOVERY = json.loads((HERE/'evidence'/'recovery.json').read_text())
CHECKS = json.loads((HERE/'evidence'/'checks.json').read_text())


def test_launch_inputs_locked():
    for name, digest in RECOVERY['common']['code'].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest() == digest
    assert RECOVERY['common']['curriculum'] == 'original_targets_v1'
    assert RECOVERY['common']['prefix_transform_rows'] == 8
    for name, digest in META['common']['code'].items():
        if name != 'fit.py':
            assert RECOVERY['common']['code'][name] == digest
    assert list(RECOVERY['fits'].values()) == list(META['fits'].values())
    assert META['common']['code']['fit.py'] != RECOVERY['common']['code']['fit.py']
    fits = list(META['fits'].values())
    assert sorted((r['arm'],r['seed']) for r in fits) == [
        ('opposed',17),('opposed',53),('serial',17),('width',17),('width',53)]
    assert META['common']['steps'] == 8000 and META['common']['batch'] == 24


def test_replay():
    check = CHECKS['9630842']['result']
    assert check['replay'] is True and check['input_gradient'] > 0
    assert check['rows'] == 16 and check['parameters'] == 1773064
    assert sum(v['gpu_seconds'] for v in CHECKS.values()) == 114
    assert check['config'] == META['common']['base']


def test_final_gradient_and_self_replay():
    latest = CHECKS['9630865']
    for name in ('audit.py','backbone.py','descent.py','run.slurm'):
        assert latest['sources'][name] == META['common']['code'][name]
    for arm, report in latest['result'].items():
        assert report['endpoint_only']['core'] > 0
        if arm == 'serial':
            continue
        assert report['parameters'] == 1910476
        assert report['route']['no_message_parity']
        for field in ('priority','axes','vote','write','accept'):
            assert 0 < report['endpoint_only'][field] < float('inf')
        assert len(report['endpoint_only']['rounds']) == 2
        for trace in report['endpoint_only']['rounds']:
            assert len(trace) == 3 and all(0 < x < float('inf') for x in trace)


def test_solver_boundary_and_work():
    tree = ast.parse((HERE/'descent.py').read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            names = {n.id for n in ast.walk(node) if isinstance(n,ast.Name)}
            assert not names.intersection({'truth','targets','labels','answer','score_maze'})
    line = next(n for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Tuple))
    prefix, private, rounds, recover = ast.literal_eval(line.value)
    assert (prefix+private*rounds+recover) == 34
    assert (prefix+3*private*rounds+recover)*8*5 == 1680
    assert 'test.csv' not in (HERE/'fit.py').read_text() + (HERE/'backbone.py').read_text()
