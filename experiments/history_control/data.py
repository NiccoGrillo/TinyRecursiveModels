"""Audit one new, disjoint test set for the longer training comparison."""
import argparse
from pathlib import Path
import hashlib
import json

from ..conditional_paths.data import PRIOR, SPLITS, TRAIN_SHA, audit_file, exclusion_masks, masks


def audit(old,source):
    with (old/"maze"/"test.csv").open("rb",buffering=0) as ref:
        exclude = exclusion_masks(ref)
    _,official,_ = audit_file(old/"maze"/"train.csv",exclude,1000,TRAIN_SHA)
    exclude |= official
    meta = json.loads((Path(__file__).parent.parent/"conditional_paths/evidence/validation.json").read_text())
    previous = {f"branch/{k}.csv":(n,meta[k]["sha256"]) for k,(_,n) in SPLITS.items()}
    for name,(n,sha) in {**PRIOR,**previous}.items():
        path = old/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise ValueError(f"{name} digest")
        walls = masks(path)
        if len(walls)!=n:
            raise ValueError(f"{name} size")
        exclude |= walls
    report,_,_ = audit_file(source,exclude,16384)
    return dict(test=dict(seed=8051249,excludes=len(exclude),**report),previous=previous)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("old",type=Path)
    p.add_argument("new",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    args.out.write_text(json.dumps(audit(args.old,args.new),indent=2,allow_nan=False)+"\n")
