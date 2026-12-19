"""Replay all three studies directly from the released numerical artifacts."""
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from experiments.maze_transfer import verify as serial
from experiments.trajectory_reader import plots, verify


def test_training_and_prediction_sources():
    jobs = verify.history()
    costs = verify.provenance(jobs,include_combined=False)
    assert len(costs["methods"]) == 10
    assert len(jobs["fits"]) == 8
    for v in costs["methods"].values():
        assert abs(v["ms_per_maze"]*v["throughput"]-1000)<1e-8


def test_synthesis_cases():
    d = verify.diagnostic(verify.EVIDENCE)
    assert d==verify.read(verify.EVIDENCE/'diagnostics.json')
    y = verify.read(verify.EVIDENCE/'report.json')
    m = y['primary']['tenth']['time']
    assert d['exact']['time']['supplied']==m['supplied_when_absent']
    assert d['exact']['time']['correct_standalone']==m['tenth_correct']
    for name,q in d['ranking'].items():
        c = y['primary']['comparisons'][f'{name}_minus_{name}_energy']
        assert q['gains']==c['gains']==q['gain_other_shortest']+q['gain_previously_not_strict']
        assert q['losses']==c['losses']==q['loss_other_shortest']+q['loss_now_not_strict']


def test_final_reports_and_figures():
    if not (serial.E/'report.json').is_file():
        pytest.skip('waiting for all five independent transfer evaluations')
    serial.replay()
    verify.replay()
    for path, body in [(serial.E.parent/'serial.svg',plots.transfer(verify.read(serial.E/'report.json'))),
                       (verify.HERE/'performance.svg', plots.reader(verify.read(verify.EVIDENCE/'report.json'),
                                                                  verify.read(verify.EVIDENCE/'cost.json')))]:
        assert Path(path).read_text()==body
        assert ET.fromstring(body).attrib['width']=='1200'
