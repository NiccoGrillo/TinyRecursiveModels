"""Geometry and split checks with synthetic arrays only."""
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SPEC = importlib.util.spec_from_file_location('label_audit', HERE/'labels.py')
LABELS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LABELS)


def test_tie_on_a_square():
    x = np.array([[3,2],[2,4]])
    y = LABELS.convention(x)
    assert y.tolist() == [[3,2],[5,4]]
    # Clockwise rotation makes the previously vertical step horizontal.
    assert not np.array_equal(LABELS.convention(np.rot90(x,-1)), np.rot90(y,-1))


def test_position_permutations_preserve_distinct_features():
    order = np.stack(LABELS.transformed(np.arange(900).reshape(1,30,30))).reshape(8,-1)
    assert len(set(map(tuple,order))) == 8
    z = np.arange(900*3).reshape(900,3)
    for f in range(8):
        inverse = order[f].argsort()
        assert np.array_equal(z[order[f]][inverse],z)
    assert np.array_equal(np.arange(8000)%1000,np.tile(np.arange(1000),8))


def test_training_only_audit():
    record = json.loads((HERE/'evidence'/'labels.json').read_text())
    source = json.loads((HERE/'evidence'/'recovery.json').read_text())
    assert record['train_sha'] == source['common']['train_source']
    assert record['agrees'][0] == 1000
    assert 8*record['rows']-sum(record['agrees']) == record['differs'] == 6062
    assert sum(record['changed_cells']) == record['total_changed'] == 279162
