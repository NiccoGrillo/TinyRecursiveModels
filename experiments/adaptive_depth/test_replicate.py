"""Synthetic accounting for long repeated trials, including unedited controls."""
import numpy as np
from .replicate import ARMS,fixed
from .deep import play


def test_last_branch_and_redistribution():
    c = np.full((64,121),.55)
    pc = np.full((64,15,6),.5)
    pc[0,14,1] = .99
    stop = np.arange(64)>=1
    w,d,history,k,calls = fixed((stop,c,pc),"cycle")
    assert [w[0],d[0],history[0],k[0],calls]==[122,62,32767,206,92]
    assert (w[stop]==6).all()
    for arm in ARMS:
        w,d,history,k,calls = fixed((~stop,c,pc),arm)
        assert w.sum()==1024 and w.max()<=126 and (d<=w).all()


def test_deep_implementation_matches_frozen_prefix_arms():
    rng = np.random.default_rng(16)
    for active in (2,18,28,64):
        c = rng.uniform(.40,1,(64,121))
        pc = rng.uniform(.40,1,(64,15,6))
        stop = np.arange(64)>=active
        for arm in ("serial","early"):
            w,d,o,k,n = fixed((stop,c,pc),arm)
            wx,dx,kx = play(c,pc[:,0,:2],stop,126,160,"round",arm=="early")
            assert np.array_equal(wx,w) and np.array_equal(dx,d)
            assert np.array_equal(k,kx)
