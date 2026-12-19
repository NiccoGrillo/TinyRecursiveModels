"""Static and synthetic tests of the exact source sent to Isambard."""
import ast
import csv
import json

import pytest

from . import launch, stage


def function(body, name):
    return next(x for x in ast.parse(body).body if getattr(x, 'name', '') == name)


def test_locked_build_and_single_difference():
    packages = stage.sources()
    assert stage.manifest(packages) == json.loads((stage.EVIDENCE/'code.json').read_text())
    native, plain = packages['native2'], packages['plain2']
    assert native.keys() == plain.keys()
    assert [k for k in native if native[k] != plain[k]] == ['fit.py']
    # Compare complete syntax trees after reverting the three intended edits.
    text = plain['fit.py'].decode().replace('ordinary_prefix_v1','original_targets_v1')
    text = text.replace('prefix_transform_rows=0', 'prefix_transform_rows=BATCH//3')
    text = text.replace('x.device) < 0, ids', 'x.device) < len(x)//3, ids')
    text = text.replace('x.device) < 0) &', 'x.device) < BATCH//3) &')
    assert ast.dump(ast.parse(text)) == ast.dump(ast.parse(native['fit.py']))
    assert launch.TEST == stage.TEST
    assert launch.CARRY == json.loads((stage.OLD/'evidence/jobs'/launch.REUSE/'done.json').read_text())['ema_sha']


def test_only_question_reaches_inference(tmp_path):
    text = stage.predictor().decode()
    func = function(text, 'transfer_rows')
    namespace = {'COUNT': 2}
    exec(compile(ast.Module(body=[func], type_ignores=[]), 'reader', 'exec'), namespace)
    path = tmp_path/'file.csv'
    with path.open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerows([['question','answer'],[' A','never'],['B ','use']])
    assert namespace['transfer_rows'](path, 'question') == [{'question':' A'},{'question':'B '}]
    namespace['COUNT'] = 1
    with pytest.raises(ValueError):
        namespace['transfer_rows'](path, 'question')
    assert text.index('arrays, timing = solve(') < text.index("transfer_rows(checked(path, TEST), 'answer')")
    assert 'predictions.npz' not in text
    # Compare the solver itself to the previous inference routine.
    original = (stage.OLD/'predict.py').read_text()
    for name in ('solve_batch','solve','score'):
        ref = original.replace('range(1, 9)', 'range(1, 5)').replace('if p < 8:', 'if p < 4:')
        assert ast.dump(function(text, name)) == ast.dump(function(ref, name))


def test_refuse_changed_template_or_reordered_ledger(tmp_path):
    with pytest.raises(ValueError):
        stage.edit('abcabc','abc','x')
    path = tmp_path/'fit.tsv'
    assert launch.ledger(path, launch.FITS) == []
    path.write_text('1 native2 serial 53\n2 plain2 serial 17\n')
    assert launch.ledger(path,launch.FITS) == ['1','2']
    path.write_text('1 native2 serial 53\n1 plain2 serial 17\n')
    with pytest.raises(ValueError):
        launch.ledger(path,launch.FITS)
    path.write_text('1 plain2 serial 53\n')
    with pytest.raises(ValueError):
        launch.ledger(path,launch.FITS)
