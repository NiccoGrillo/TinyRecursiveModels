"""End-to-end C9 panel alignment and receipt checks on generated fixtures."""
from types import SimpleNamespace
import numpy as np
import pytest
from . import c9_score as s


def bank(seed,r,history=False):
    policies = s.c8_live.POLICIES if history else s.c9_live.names(seed)
    n,p = 1000,len(policies)
    g = np.broadcast_to(np.array([3,5,4],np.uint8),(n,p,8,3)).copy()
    # Make the original's first group solve a different fraction per seed.
    if not history:
        g[{17:884,53:870,107:913}[seed]:,4:7,:,1]=2
        if seed==17:
            g[:20,7,:,1]=2
    energy=np.zeros((n,p,8),np.float32)
    keep=np.zeros_like(energy,dtype=bool)
    keep[:,:,0]=True
    return dict(policies=np.asarray(policies),selectors=np.asarray(s.c8_live.SELECTORS),
                draws=np.array([s.c9_live.draw(seed,r,b) for b in range(63)],np.int64),
                grids=g,energy=energy,score=energy,keep=keep,choices=np.zeros((n,p,3),np.uint8))


def test_prediction_to_report(tmp_path,monkeypatch):
    prior=tmp_path/"9851709"
    prior.mkdir()
    args=SimpleNamespace(previous=prior,out=tmp_path)
    records=[]
    for arm in s.HISTORY:
        for r in range(3):
            path=prior/f"{arm}-{r}.npz"
            np.savez_compressed(path,**bank(17,r,True))
            records.append(dict(name=arm,repeat=r,bank=s.sha(path)))
    s.write(prior/"sealed.json",dict(test=s.benchmark.TEST_SHA,reader=s.PINS[17][2],
            reader_source=s.A3,seed=17,records=records))
    monkeypatch.setattr(s,"C8",s.sha(prior/"sealed.json"))
    monkeypatch.setattr(s.c9_live,"deploy",lambda ops,pairs,reader,tokens,seed,r:(bank(seed,r),{}))
    monkeypatch.setattr(s.c9_live,"intervene",lambda reader,tokens,b:(b["choices"],b["choices"][:,:,0]))
    roles={k:dict(a=0,b=1) for k in s.ARMS}
    originals=dict.fromkeys(s.SEEDS,0)
    records=s.predict(args,None,None,roles,originals,originals)
    assert len(records)==15 and not any(q["replay_mismatches"] for q in records)
    maze=SimpleNamespace(score_maze=lambda x,g,y:dict(shortest_path=g[1]==5))
    x=np.tile([3,2,4],(1000,1))
    y=np.tile([3,5,4],(1000,1))
    seal=dict(records=records)
    rows=s.grade(args,seal,x,y,maze)
    report,outcomes=s.analyze(rows)
    assert report["matches_mix1_counts"] and not report["passes"]
    assert report["rates"]["tied"]["correct"]["available"][0]==2940
    assert len(report["diagnostic"])==12
    assert report["diagnostic"]["c8_split_mean_mix"]["n"]==6000
    assert outcomes["split"].shape==(3,4,3,1000,4,3)
    s.write(tmp_path/"aggregate.json",report)
    del rows["53",0]
    with pytest.raises(ValueError,match="missing deployment"):
        s.analyze(rows)
    (tmp_path/"reader-17-0.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="reader seal changed"):
        s.grade(args,seal,x,y,maze)
