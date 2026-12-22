"""Cross-draw role advantage. No real data or model calls."""
import numpy as np
import pytest
from . import c8_repeat as r


def test_cross_disjoint_and_same():
    a=np.zeros((100,3,2),bool)
    a[:10]=True
    b=np.roll(a,10,axis=0)
    d=r.persistence(a,b)
    assert d["cross_draw_pp"]==d["observed_mix_vs_average_pp"]==10
    assert d["A_only"]==dict(layouts=10,events=60,fresh_comparisons=240,successes=dict(A=240,B=0))
    assert d["B_only"]["successes"]==dict(A=0,B=240)
    assert r.persistence(a,a)["cross_draw_pp"]==0


def test_one_lucky_draw_does_not_count_as_replication():
    a=np.zeros((20,3,2),bool)
    a[:,0]=True
    d=r.persistence(a,np.zeros_like(a))
    assert d["cross_draw_pp"]==0 and d["observed_mix_vs_average_pp"]>16
    assert d["A_only"]["successes"]==dict(A=0,B=0)


def test_all_distinct_repeat_pairs():
    z=np.random.default_rng(42).integers(0,2,size=(2,1000,3,2)).astype(bool)
    a,b=z
    d=r.persistence(a,b)
    def mix(x,y):
        return np.mean([(x[:,i,h] | y[:,j,k]).mean()
                        for i in range(3) for j in range(3) if i!=j
                        for h in range(2) for k in range(2)])
    assert abs(d["cross_draw_pp"]-50*(mix(a,b)+mix(b,a)-mix(a,a)-mix(b,b)))<1e-6
    f=np.zeros((1000,3,4,8,3),bool)
    for i,letters in enumerate(((a,a),(a,b),(b,a),(b,b))):
        for j,side in enumerate(letters):
            f[:,:,i,j*4]=side[:,:,j,None]
    picks=np.full((1000,3,4),2,np.uint8)
    f[:100,:,1:3,2,1:]=True
    f[:100,:,(0,3),2,1:]=True
    details=r.describe(f,picks)
    assert details["exact"]==d and details["missed_exact"]["valid_alternative"]>0
    f[0,0,1,1]=True
    with pytest.raises(ValueError):
        r.describe(f,picks)
