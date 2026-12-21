"""Descriptive influence of individual batches and repeated decisions on frozen outcomes."""
import json
from pathlib import Path
import numpy as np

from . import analyze as a
from .sudoku import require


def summary(effect,batch,strata):
    """Preserve stratum weights when omitting one batch, keeping repeats together."""
    require(effect.shape[1]%(batch*strata)==0,"incomplete group")
    n=effect.shape[1]
    scores=effect.mean(0)
    means=scores.reshape(strata,-1,batch).mean(-1)
    overall=float(100*means.mean())
    deviations=means-means.mean(1,keepdims=True)
    without=overall-100*deviations/(strata*(means.shape[1]-1))
    return dict(puzzles=n,any_change=int((effect!=0).any(0).sum()),more=int((scores>0).sum()),fewer=int((scores<0).sum()),
                same=int((scores==0).sum()),net_decisions=int(effect.sum()),
                by_repeat=[dict(gains=int((t>0).sum()),losses=int((t<0).sum())) for t in effect],
                change_pp=overall,omitting_one_batch_pp=[float(without.min()),float(without.max())])


def compute(work,maze=False):
    data=json.loads((a.OUT/("maze.json" if maze else "fresh.json")).read_text())
    require(data["replayed"],"incomplete replay")
    if maze:
        rows=data["natural"]["pairs"]
        path=work/"maze/jobs"/data["job"]/"outcomes.npz"
        require(a.sha(path)==data["outcomes_sha"],"wrong flags")
        with np.load(path,allow_pickle=False) as rec:
            hits={name:rec["strict"][:,:3072,j].astype(int) for j,name in enumerate(data["columns"])}
    else:
        rows=data["pairs"]
        _,exact,_=a.load_runs([work/"sudoku/jobs"/data["jobs"][0]],test=work/"stress.npz")
        hits={k:a.stack(exact,k).astype(int) for k in data["groups"]}
    checks=[]
    for row in rows:
        if "status" not in row:
            continue
        x,y=row["a"],row["b"]
        result=summary(hits[x]-hits[y],16 if maze else 64,1 if maze else 2)
        require(abs(result["change_pp"]-row["delta_pp"])<1e-8,"different outcome")
        if not maze:
            effect=hits[x]-hits[y]
            levels=np.repeat([0,1],effect.shape[1]//2)
            result["strata"]=[a.estimate(effect[:,levels==k],levels[levels==k],False) for k in (0,1)]
            if len(effect)>1:
                result["leave_draw_out"]=[a.estimate(np.delete(effect,i,axis=0),levels,False)
                                          for i in range(len(effect))]
        checks.append(dict(a=x,b=y,**result))
    require(len(checks)==(2 if maze else 4),"wrong comparisons")
    return checks


if __name__=="__main__":
    import sys
    work=Path(sys.argv[1])
    rows=compute(work)+compute(work,True)
    a.save(a.OUT/"influence.json",dict(post_hoc=True,rows=rows))
