"""Synthetic phase and parity tests only."""
import numpy as np
from .lanes import fixed,POLICIES
from .replicate import fixed as benchmark


def test_lane_prices_and_upstream_equivalence():
    rng = np.random.default_rng(116)
    for n in (1,5,11,22,32,63,64):
        for ceiling in (.95,1.):
            obs = rng.uniform(.5,ceiling,(64,201))
            stopped = np.arange(64)>=n
            c = obs[:,:121]
            pc = np.zeros((64,15,6))
            for j in range(15):
                pc[:,j,:2] = obs[:,121+4*j:123+4*j]
            w,d,history,k,calls = benchmark((stopped,c,pc),"cycle")
            for arm in POLICIES:
                w2,d2,t2,k2,calls2 = fixed(arm,obs,stopped)
                assert w2.max()<=126 and w2.sum()<=1024
                assert (w2[stopped]==6).all()
                if arm=="pair":
                    assert np.array_equal(w2,w) and np.array_equal(d2,d)
                    assert np.array_equal(history,(1<<t2)-1) and calls2==calls
                    expected = np.where(k<121,k,k-2*((k-121)//6))
                    assert np.array_equal(k2,expected)
                else:
                    assert np.array_equal(w2,d2+2*t2)
