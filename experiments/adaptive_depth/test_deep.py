"""Cross-check a separate implementation on synthetic confidence streams."""
import numpy as np
from .deep import rewards,play
from .fit import targets
from .schedule import decide


def test_independent_serial_early_and_reward_parity():
    rng = np.random.default_rng(117)
    n = 192
    score = rng.uniform(.3,1,(n,121))
    pc = rng.uniform(.3,1,(n,6,2))
    stop = rng.random(n)<.4
    counts = rng.integers(76,82,(n,121))
    pairs = rng.integers(76,82,(n,6,2))
    cached = dict(c=score[:,:25],pc=pc,counts=counts[:,:25],pcounts=pairs,
                  exit=stop,features=np.zeros((n,6,40)))
    _,y,stage = targets(cached)
    direct = rewards(dict(score=score,counts=counts,pc=pc[:,0],pair=pairs[:,0],stop=stop))
    assert np.allclose(direct[~stop],y[stage==0])
    for arm in ("early","serial"):
        r = decide((stop,score[:,:25],pc),{},arm,48)
        w,d,j = play(score,pc[:,0],stop,30,48,"round",arm=="early")
        assert np.array_equal(w,r["work"]) and np.array_equal(d,r["depth"])
        assert np.array_equal(r["winner"],np.where(j>=121,j-96,j))


def test_aggressive_spending_and_exit():
    score = np.full((64,121),.55)
    score[0,119] = .992
    pc = np.zeros((64,2))
    stop = np.zeros(64,bool)
    w,d,j = play(score,pc,stop,126,48,"focus",False)
    assert w[:3].tolist()==[126,78,6] and w.sum()==576
    assert j[0]==119 and np.array_equal(w,d)
    w,d,j = play(score,pc,stop,30,48,"order",True)
    assert max(w)==30 and max(d)==26 and w.sum()==576
    assert (w==6).sum()==56
