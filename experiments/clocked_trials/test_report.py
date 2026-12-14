"""Check analysis with synthetic delivery records and exact expected contrasts."""
import numpy as np
from .report import observe,compare,common


def test_last_completed_excludes_late_answer_and_charges_it():
    r = dict(ms=[820.,1600.,1600.1],calls=[16,32,48],totals=[1024,1216,1344],peak=[16,32,48],
             checkpoints={"0":dict(correct=[65]*64),"1":dict(correct=[80]*64),"2":dict(correct=[81]*64)})
    y,t = observe(r,1600)
    assert y==[80]*64 and t[:7]==[19.,32,1600.,32,0,1,21.]
    assert observe(r,800)[0]==[-1]*64 and observe(r,None)[0]==[81]*64


def test_preserve_seeds_and_pools():
    y = np.zeros((64,1,64),bool)
    y[:,:,1] = True
    b = np.zeros((64,3,64),bool)
    b[:,1,2] = True
    b[:,2,:2] = True
    r = compare(y,b)
    assert r["net"]==[64,0,-64] and r["ci"]==[0.,0.]
    b[:,2,0] = False
    r = compare(y,b)
    assert np.allclose(r["ci"],100/(64*3))


def test_expected_rank_shuffle():
    ok = np.zeros((64,4),int)
    ok[0,0],ok[1,2] = 81,81
    ranks = np.zeros(64,int)
    ranks[1] = 2
    pool = dict(audit=dict(funded=np.arange(64)<3,prior=np.arange(64)==2,
                           result=ok,response=ranks,motion=np.zeros(64,int)))
    stats = common([pool]*64)
    assert stats["eligible"]==128
    diff = stats["response_minus"]["rank_shuffle"]
    assert diff["total"]==64. and diff["ci"]==[50.,50.]
