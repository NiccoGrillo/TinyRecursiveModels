"""Numerical checks of the common subset, seed handling and width."""
import numpy as np
from .stress_report import subtotal,sources,overlap
from .report import width


def test_subset_contrast():
    a = np.zeros((64,1,64),bool)
    a[:,:,:2] = True
    b = np.zeros((64,3,64),bool)
    b[:,1,:2] = True
    b[:,2,2] = True
    keep = np.zeros_like(a)
    keep[:,:,1:3] = True
    r = subtotal(a,b,keep)
    assert r["gain"]==[64,0,64] and r["loss"]==[0,0,64]
    assert np.allclose(r["ci"],100/6) and abs(r["pp"]-100/6)<1.e-5


def test_overlap_only_on_initial_failures():
    first = np.array([[[1,1,1,1,0]]],bool)
    other = np.array([[[1,1,0,1,1],[1,0,0,1,1],[1,0,0,1,0]]],bool)
    keep = np.array([[[1,1,1,0,1]]],bool)
    r = overlap(first,other,keep)
    assert r==dict(by_lower_successes=[[0,0,1,0],[1,1,0,1]],shared=2,all_three=1)


def test_saved_sources():
    saved = np.array([[[0,120,121,122,127,128]]])
    mask = np.array([[[1,1,1,1,1,1],[1,1,0,1,0,1]]],bool)
    assert sources(saved,mask)==dict(prefix=[1,1],parent=[1,1],first_pair=[2,1],later_pair=[2,1])


def test_physical_width():
    v = dict(totals=[1024,2560,2688],calls=[16,32,48],ms=[321,700,1100])
    assert width(v,300)==0
    assert width(v,500)==64
    assert width(v,700)==96 and width(v,None)==96
