"""Training-only audit of a potential target. Read private tables, emit aggregate counts."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import sys
import numpy as np


def labels(symbols,truth):
    # +1 aligned, -1 crossed, 0 neither. No assumptions about Sudoku units.
    correct = symbols==truth[:,:,None]
    assert (correct.sum(-1)<=1).all()
    rank = correct[:,:,0].astype(int)-correct[:,:,1].astype(int)
    i,j = np.array(list(combinations(range(4),2))).T
    return rank[:,i]*rank[:,j]


def compare(stage,prior,symbols,truth,outcome,sites,hist):
    i,j = np.array(list(combinations(range(4),2))).T
    row = np.arange(len(prior))[:,None,None]
    def margin(s):
        x = hist[:,s][row,sites[:,:,None],symbols].astype(float)
        return x[:,:,0]-x[:,:,1]
    def direction(d):
        return np.sign(d[:,i]*d[:,j])
    target = labels(symbols,truth)
    trials = direction(margin(3)-margin(4))
    parent = direction(margin(2)-margin(1))
    value = outcome[:,4:].astype(int).sum(2).reshape(-1,6,2)
    gap = value[:,:,0]-value[:,:,1]
    result = {}
    for step in (1,2,3):
        keep = (stage==step) & ~prior
        t = target[keep]
        g = gap[keep]
        hit = t*g
        counts = dict(histories=int(keep.sum()),pairs=int(t.size),aligned=int((t>0).sum()),
            crossed=int((t<0).sum()),prefer_correct=int((hit>0).sum()),
            prefer_opposite=int((hit<0).sum()),ties_both_present=int(((g==0)&(t!=0)).sum()),
            oracle_units=int(np.abs(g).sum()), oracle_units_both=int(np.abs(g[t!=0]).sum()),
            truth_units=int(hit.sum()))
        for name,x in (("trial",trials),("parent",parent),("always_aligned",np.ones_like(gap))):
            prediction = x[keep]
            counts[name] = dict(correct=int((prediction*t>0).sum()),wrong=int((prediction*t<0).sum()),
                                units=int((prediction*g).sum()))
        result[step] = counts
    return result


def summarize(root,jobs):
    parts = []
    hashes = {}
    for n,job in enumerate(jobs):
        src = root/job/"train.npz"
        meta = json.loads((src.parent/"bank.json").read_text())
        spec = meta["parts"]["train"]
        hashes[job] = sha256(src.read_bytes()).hexdigest()
        assert meta["shard"]==n and hashes[job]==spec["sha"]
        with np.load(src,allow_pickle=False) as io:
            parts.append({k:io[k] for k in ("stage","prior","symbols","truth","outcome","sites","hist")})
    data = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    assert len(data["stage"])==18267 and len(parts)==4
    stats = compare(**data)
    for d in stats.values():
        for name in ("trial","parent","always_aligned"):
            h = d[name]
            h["pp"] = h["units"]*100/(6*d["pairs"])
            h["accuracy"] = .5+.5*(h["correct"]-h["wrong"])/(d["aligned"]+d["crossed"])
        for field in ("oracle_units","oracle_units_both","truth_units"):
            d[field+"_pp"] = d[field]*100/(6*d["pairs"])
    return dict(train=hashes,numpy=np.__version__,by_stage=stats)


if __name__=="__main__":
    print(json.dumps(summarize(Path(sys.argv[1]),sys.argv[2:]),indent=2,allow_nan=False))
