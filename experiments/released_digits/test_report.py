from itertools import combinations
import numpy as np
from .report import decompose,paired,select_serial


def test_truth_matched_decomposition():
    values = np.asarray([[i in ab for ab in combinations(range(9),2)] for i in range(9)],float)
    top = values[:,0]
    terms = decompose(values,top,np.arange(9))
    assert np.allclose(terms["residual"],0) and np.allclose(terms["total"],terms["inclusion"])
    assert np.allclose(terms["inclusion"],[1,1]+[-2/7]*7)


def test_ties_and_retirement():
    ok = np.zeros((2,24),bool)
    score = np.zeros_like(ok,dtype=float)
    ok[:,7] = True
    score[:,6:8] = .8
    score[0,0] = .9
    top,both,coverage = paired(score,ok)
    assert not top[:,0].any() and coverage[:,0].all() and np.allclose(both[:,0],[0,.5])
    ok[:,2] = True
    score[:,2] = 1.
    score[0,1] = .99
    assert select_serial(score,ok,4).tolist()==[False,True]
