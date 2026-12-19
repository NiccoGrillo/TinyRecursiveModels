"""Only synthetic arrays and archived metadata. No TRM execution."""
import copy

import numpy as np
import pytest

from . import report
from .evaluate import charges, order, provenance
from .inputs import verify_ids
from .policy import END, END74, NAMES


def test_identity_and_costs():
    assert len(verify_ids())==81920
    assert len(NAMES)==24//2 and END==66 and END74==74
    assert len(provenance())>=70
    assert len(set(order(17)))==10
    work = np.full(1024,6)
    work[:1] = 74
    billed = charges(work,'live-101')
    # One row pays for A, B and 16 more quanta. Each call pads to 64.
    assert billed['steps']==6144+64*(4+8*4+8*2)
    assert billed['prior']==2 and billed['correction']==1


def fake_waves(monkeypatch):
    monkeypatch.setattr(report, 'WIDTH', 5)
    monkeypatch.setattr(report, 'WAVES', 20)
    waves = []
    for w in range(20):
        wave = dict(wave=w)
        for group in report.POOLS:
            items = {}
            for k in report.ARMS:
                for i,s in enumerate(report.SEEDS):
                    good = int(k=='saved' and w>=i)
                    late = dict(ids=[1,4],exact=[[0,0],[0,0]])
                    last = dict(ids=[1,4],exact=[[0,good],[0,0]],duplicate=[[0,0],[0,0]],
                                prior=[0,0],post=[good,0],retired=[good,0])
                    items[f'{k}-{s}'] = dict(correct=[1,good,0,1,0],work=[6,74,6,6,78],
                                             late=late,late74=last)
            wave[group]=dict(policies=items)
        waves.append(wave)
    return waves


def test_statistic_and_gates(monkeypatch):
    waves = fake_waves(monkeypatch)
    obj = report.report(waves)
    assert all(obj['gates'].values())
    k = 'plain/saved-plain/normal'
    assert obj['mechanism'][k]['through']==[20,19,18]
    by_wave = np.array([1.,2.,*([3.]*18)])/15
    draws = np.random.default_rng(192074).integers(0,20,(20000,20))
    direct = np.percentile(by_wave[draws].mean(1)*100,[2.5,97.5])
    np.testing.assert_allclose(obj['final'][k]['ci'],direct)
    for w in waves:
        a = w['balanced']['policies']
        a['normal-151'] = copy.deepcopy(a['saved-151'])
    assert report.report(waves)['gates']['robust'] is False
    for w in waves:
        a = w['plain']['policies']
        a['saved-211'] = copy.deepcopy(a['normal-211'])
    assert report.report(waves)['gates']==dict(primary=False,robust_tested=False,robust=None)


def test_incompatible_inputs(monkeypatch):
    waves = fake_waves(monkeypatch)
    with pytest.raises(ValueError):
        report.report(waves[:-1])
    a = waves[0]['plain']['policies']['saved-101']['late74']
    a['ids'] = [0,4]
    with pytest.raises(ValueError,match='Paid row'):
        report.report(waves)
    a['ids'] = [1,4]
    a['prior'] = [1,0]
    with pytest.raises(ValueError,match='Different history'):
        report.report(waves)
