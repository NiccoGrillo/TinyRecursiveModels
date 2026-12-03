"""Retrospective first-pivot headroom on a frozen, already evaluated parent cohort."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.adaptive_clues.feasibility import select
from experiments.proof_by_cases.audit import certify

from .audit import POLICIES, labels, public_requests, run


def main():
    p=argparse.ArgumentParser()
    for k in ("source","solver","training","membership","private","out","prior-audit",
              "proof-audit","enumerator","report"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--exclude",type=Path,nargs="+",required=True)
    a=p.parse_args()
    excluded=set()
    for path in (a.prior_audit,a.proof_audit):
        excluded.update(r["id"] for r in json.loads(path.read_text())["rows"])
    sample=select(a,salt="conditional-memory/v1/",excluded_originals=sorted(excluded),count=768)[512:]
    report=json.loads(a.report.read_text())
    measured=report["rows"]
    assert [r[0] for r in sample]==[r["id"] for r in measured]
    requests=public_requests(sample)
    result={}
    for budget in (4096,12288):
        baseline={p:[sum(x!=0 for x in r["policies"][str(budget)][p]["certificates"])
                     for r in measured] for p in POLICIES}
        cheapest=max(baseline,key=lambda p:sum(baseline[p]))
        for mode in (False,True):
            scored=labels(run(a.solver,requests,"labels",budget,int(mode)))
            assert len(scored)==len(sample)
            best=np.array([int(g[:,8].max()) if len(g) else 16 for g in scored])
            first=np.array([int(g[0,8]) if len(g) else 16 for g in scored])
            rival="paired_memory" if mode else "paired_common"
            assert first.tolist()==baseline[rival]
            delta=best-np.array(baseline[cheapest])
            result[f"{budget}_{'memory' if mode else 'common'}"]=dict(
                oracle_certified=int(best.sum()),heuristic_certified=int(first.sum()),
                parents_improved_vs_heuristic=int((best>first).sum()),
                best_measured=cheapest,best_measured_certified=sum(baseline[cheapest]),
                mean_gain_vs_best=float(delta.sum()/4096),
                parents_improved_vs_best=int((delta>0).sum()),parents_lost_vs_best=int((delta<0).sum()))
    exact=[]
    for _ in range(3):
        start=perf_counter()
        certify(a.enumerator,sample,node_limit=3_000_000)
        exact.append(perf_counter()-start)
    result["exact_reference"]=dict(parents=256,certified_queries=4096,verify_seconds=exact)
    a.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
