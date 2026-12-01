"""Compute the same-device native clock frontier at the communicating model's latency."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument("measurements",type=Path)
    p.add_argument("archive",type=Path)
    a=p.parse_args()
    data=json.loads(a.measurements.read_text())
    rows=data["rows"]
    with gzip.open(a.archive/"sudoku-communicate-seed-17.json.gz","rt") as f:
        seed=json.load(f)
    assert seed["checkpoint_sha"]==data["checkpoint_sha"]
    assert [(r["id"],r["comm"]) for r in rows]==[(r["id"],r["exact"]) for r in seed["held"]["ood"]["rows"]]
    ms=data["median_ms"]
    target=ms["communicate"]
    clocks=[k for k in ms if k!="communicate"]
    obs={k:np.array([float(r["native"][k]) for r in rows]) for k in clocks}
    accepted=[k for k in clocks if ms[k]<=target]
    best=max(accepted,key=lambda k:obs[k].sum())
    candidates=[(k,k,0.,obs[k]) for k in accepted]
    for i in accepted:
        for j in clocks:
            if ms[j]>target:
                alpha=(target-ms[i])/(ms[j]-ms[i])
                candidates.append((i,j,alpha,(1-alpha)*obs[i]+alpha*obs[j]))
    left,right,alpha,expected=max(candidates,key=lambda c:c[3].mean())
    comm=np.array([float(r["comm"]) for r in rows])
    delta=comm-expected
    rng=np.random.default_rng(8117)
    idx=rng.integers(len(rows),size=(5000,len(rows)))
    summary=dict(median_ms=ms,exact={k:int(x.sum()) for k,x in obs.items()},
                 n=len(rows),communicate=int(comm.sum()),best_deterministic=best,
                 mixture=dict(left=left,right=right,right_fraction=alpha,expected_exact=float(expected.sum())),
                 difference=float(delta.mean()),conditional_interval=np.quantile(delta[idx].mean(1),[.025,.975]).tolist())
    (a.archive/"frontier-summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    (a.archive/"frontier.json.gz").write_bytes(gzip.compress(a.measurements.read_bytes(),mtime=0))


if __name__=="__main__":
    main()
