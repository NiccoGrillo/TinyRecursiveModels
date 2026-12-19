"""Cross-check selected answers before pooling, without loading a model or original puzzles."""
import numpy as np

from .report import SEEDS
from .verify import load, replay, ROOT, read
from .diagnostics import describe
from .plot import figure


def test_replay_real_archive():
    result = replay()
    waves,_,_ = load()
    assert describe(waves)==read(ROOT/'repeats.json')
    assert figure(result)==(ROOT.parent/'comparison.svg').read_text()
    for arm in ('normal','repeat','delayed'):
        key = 'plain/saved-plain/'+arm
        row = result['final'][key]
        differences = []
        for i,s in enumerate(SEEDS):
            deltas = []
            for w in waves:
                p = w['plain']['policies']
                a, b = p['saved-'+str(s)], p[arm+'-'+str(s)]
                d = np.subtract(a['correct'],b['correct'])
                assert ((d==0) | (np.asarray(a['work'])>=74)).all()
                deltas.append(d)
            table = np.stack(deltas)
            assert int((table==1).sum())==row['wins'][i]
            assert int((table==-1).sum())==row['losses'][i]
            differences.append(table)
        rng = np.random.default_rng(192074)
        ids = rng.integers(80,size=(20000,80))
        diff = np.mean(differences,axis=(0,2))
        np.testing.assert_allclose(np.mean(diff)*100,row['pp'])
        np.testing.assert_allclose(np.percentile(diff[ids].mean(1)*100,[2.5,97.5]),row['ci'],atol=1.e-10)
