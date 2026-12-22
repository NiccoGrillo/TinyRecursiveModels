"""Descriptive post hoc audits on previously graded data. No model execution.

python -m experiments.cooperative.coverage_audit C6_ROOT A3_SCORE_DIR
"""
import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

from . import c6_score as c6
from ..normalized import verify_selection as norm


def categories(available, valid, distinct):
    """Separate diversity of grids from coverage of unsolved layouts."""
    def partition(mask):
        return dict(n=int(mask.sum()),
                    repeat_valid=int((mask & ~distinct & valid).sum()),
                    repeat_invalid=int((mask & ~distinct & ~valid).sum()),
                    new_valid=int((mask & distinct & valid).sum()),
                    new_invalid=int((mask & distinct & ~valid).sum()))
    c6.require(not ((~available) & (~distinct) & valid).any(), "duplicate rescue")
    return dict(covered=partition(available), missed=partition(~available))


def generated(root):
    path=c6.EVIDENCE/"c6_results.json"
    r=c6.read(path)
    c6.require(r["verified"] and r["split"]=="dev", "development only")
    m=root/"mirror-dev"
    cases=root/"eval-dev"
    meta,x=c6.cohort(cases,r["cohort"])
    requests=[(m/"jobs"/j["job"],j["sealed_sha"]) for j in r["jobs"]]
    jobs,headers,_,_=c6.verify_runs(requests,meta,r["cohort"],m)
    y=c6.labels(cases,meta,x)
    groups=[c6.c5.replay(f,j,p,x,y) for (f,j,_),p in zip(jobs,headers,strict=True)]
    shared,out,_=[np.concatenate(g) for g in zip(*groups,strict=True)]
    available=shared.any(1)
    distinct=np.concatenate([p["keep"][:,:-1,7] for p in headers])
    result={}
    for i,k in enumerate(c6.METHODS[:-1]):
        row=r["methods"][k]
        valid=out[:,i,2]
        c6.require(valid.sum()==row["worker"]["hits"] and
                   out[:,i,0].sum()==row["returned"]["hits"] and
                   (valid & ~available).sum()==row["conditional_worker"]["hits"],"replay")
        result[k]=categories(available,valid,distinct[:,i])
    release=c6.METHODS.index("release")
    private=c6.METHODS.index("private")
    rh=out[:,release,2]
    ph=out[:,private,2]
    changes={}
    for name,mask in (("both_wrong",~rh & ~ph),("gained",~rh & ph),
                      ("lost",rh & ~ph),("both_right",rh & ph)):
        rows=mask & ~available
        # Rows and columns 0 repeated, 1 distinct from the first seven.
        pair=2*distinct[rows,release].astype(int)+distinct[rows,private]
        changes[name]=np.bincount(pair,minlength=4).reshape(2,2).tolist()
    return dict(report_sha=c6.digest(path),methods=result,missed_transitions=changes)


def split_average(first, same):
    """Average over all fixed-size subsets per fit, including both donor orders."""
    wrong=(~first).sum(-1)
    def no_solution(k):
        prob=np.array([comb(i,k)/comb(8,k) for i in range(9)])
        return prob[wrong]
    base,other=no_solution(same),no_solution(8-same)
    return 100*float(np.mean([1-base*np.roll(other,d,0) for d in (-1,1)]))


def width_audit(first):
    """Fixed order. Use both cyclic assignments, no data-dependent pairing."""
    c6.require(first.ndim==3 and first.shape[0]==3 and first.shape[2]==8 and first.dtype==bool,"panel")
    baseline=first.any(2)
    result={}
    for same in (7,4):
        kept=first[:,:,:same].any(2)
        donor=first[:,:,same:].any(2)
        paired=np.stack([kept|np.roll(donor,shift,0) for shift in (-1,1)])
        difference=paired.astype(int)-baseline
        sums=difference.sum((0,1))
        bins=np.bincount(sums+6,minlength=13)
        weights=np.random.default_rng(2145307).multinomial(len(sums),bins/len(sums),size=50000)
        bounds=np.quantile(weights @ np.arange(-6,7)*(100./difference.size),[.025,.975])
        result[f"{same}+{8-same}"]=dict(
            base_hits=int(baseline.sum()),total=int(baseline.size),base_pct=100*float(baseline.mean()),
            split_pct=100*float(paired.mean()),net_pp=100*float(difference.mean()),
            split_hits_by_direction_and_fit=paired.sum(2).tolist(),
            gains=int((difference>0).sum()),losses=int((difference<0).sum()),
            ordered_pairs=6,paired_decisions=int(difference.size),ci95_pp=bounds.tolist(),
            all_subsets_pct=split_average(first,same))
    return result


def standard(folder):
    path=Path(__file__).parents[1]/"normalized/evidence/score.json"
    report=c6.read(path)
    flags,select,changed=norm.read_records(folder,report)
    norm.verify(flags,select,changed,report)
    result={}
    for k in ("strict","exact"):
        v=flags[k]
        def hits(a):
            return [int(n) for n in a.sum(1)]
        choices=select["local"]
        final=v[np.arange(3)[:,None],np.arange(1000),choices[:,:,0],choices[:,:,1]]
        counts={str(w):hits(v[:,:,:w,0].any(2)) for w in (1,2,4,7,8)}
        result[k]=dict(available_at_42_by_prefix=counts,split_at_42=width_audit(v[:,:,:,0]),available_all=hits(v.any((2,3))),
                       chosen_local_all_depths=hits(final))
    train_file=path.parent/"reader.json"
    audits=c6.read(train_file)["reports"]
    training={str(a["seed"]):{str(t):p["by_time"][0]["unavailable"]
              for t,p in zip(a["steps"],a["checkpoints"],strict=True)} for a in audits}
    return dict(report_sha=c6.digest(path),seeds=report["seeds"],metrics=result,
                train_sha=c6.digest(train_file),train_missing_exact_at_42=training)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dev",type=Path)
    p.add_argument("public",type=Path)
    args=p.parse_args()
    print(json.dumps(dict(exploratory=True,source_sha=c6.digest(Path(__file__)),
                          public=standard(args.public),development=generated(args.dev)),indent=2))
