"""Cross-check the archived measurements with a second implementation."""
import json
from pathlib import Path

import numpy as np

from .report import read_jobs
from .switches import diagnostic
from .verify import replay
from .plot import figure

ROOT = Path(__file__).parent/'evidence'


def test_archived_evaluation():
    report, audit = replay()
    assert figure(report,audit['timings']) == (ROOT.parent/'comparison.svg').read_text()
    arrays, _, _ = read_jobs(ROOT/'jobs')
    transitions = diagnostic(arrays)
    assert transitions == json.loads((ROOT/'switches.json').read_text())

    # Sort instead of reducing. Energy ties must retain their first index.
    ranks = np.argsort(arrays['energy'],axis=-1,kind='stable')[...,0]
    rows = np.arange(len(ranks))
    assert len(rows)==25000
    for m, endpoint in [('strict',report['primary']), *report['secondary'].items()]:
        flags = arrays[m].astype(int)
        release = flags[rows,0,ranks[:,0,0]]
        for k, s in [('native',1),('release_by_plain',0)]:
            compare = endpoint['comparisons'][k+'_minus_release']
            pooled = []
            for g in (1,2):
                new = flags[rows,g*s,ranks[:,g*s,g]]
                d = new-release
                fit = compare['fits'][g-1]
                assert fit['gains']==(d==1).sum() and fit['losses']==(d==-1).sum()
                pooled.append(d)
            assert np.isclose(compare['delta_pp'],100*np.mean(pooled))
        coverage = endpoint['native_minus_release_diagnostics']
        assert np.isclose(coverage['available']['delta_pp']-coverage['passed_over']['delta_pp'],
                          endpoint['comparisons']['native_minus_release']['delta_pp'])
    for i, seed in enumerate((17,53)):
        groups = transitions['contrasts'][f'release_rescored_{seed}']
        matrix = np.asarray(groups['all'])
        assert matrix.sum()==25000 and np.sum(groups['changed'])==groups['changed_start']
        stats = report['primary']['comparisons']['release_by_plain_minus_release']['fits'][i]
        assert stats['gains']==matrix[0,1:].sum() and stats['losses']==matrix[1:,0].sum()
