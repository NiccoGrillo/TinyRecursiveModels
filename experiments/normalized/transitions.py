"""Descriptive reanalysis of archived choices. No model calls or access to grids.

Rows are the baseline and columns are the tested method. Strict failures include
shortest paths with off-route changes. Equal classes can contain different grids.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
ORDER = ["strict_failure","other_strict_path","reference"]
COMPARISONS = [
    ("continued_mode","continued_full"), ("continued_archive","continued_full"),
    ("continued_full","continued_gain"), ("two","mixed"),
]


def require(condition):
    if not condition:
        raise ValueError("unverified or incompatible paired outcomes")


def table(exact, strict):
    require(exact.dtype == strict.dtype == np.bool_ and exact.shape == strict.shape)
    require(not (exact & ~strict).any())
    return strict.astype(np.int8)+exact


def paired(a,b):
    require(a.shape == b.shape and a.ndim == 2 and a.size > 0)
    require(all(v.dtype.kind in "iu" and v.min() >= 0 and v.max() <= 2 for v in (a,b)))
    matrices = np.stack([np.bincount(3*x+y,minlength=9).reshape(3,3) for x,y in zip(a,b,strict=True)])
    matrix = matrices.sum(0)
    strict_gain,strict_loss = matrix[0,1:].sum(),matrix[1:,0].sum()
    from_failure = matrix[0,2]-matrix[2,0]
    within_valid = matrix[1,2]-matrix[2,1]
    require(from_failure+within_valid == (b==2).sum()-(a==2).sum())
    require(strict_gain-strict_loss == (b>0).sum()-(a>0).sum())
    return dict(matrix=matrix.tolist(), by_fit=matrices.tolist(), total=int(matrix.sum()),
                strict_gain=int(strict_gain), strict_loss=int(strict_loss),
                net_exact_from_failures=int(from_failure), net_exact_from_ties=int(within_valid))


def read_arrays(path, expected):
    with path.open("rb") as f:
        require(hashlib.file_digest(f,"sha256").hexdigest() == expected)
    with np.load(path,allow_pickle=False) as rec:
        return {key:rec[key] for key in ("exact","strict","choice","archive_exact","archive_strict")
                if key in rec}


def audit(flags,bank,n,comparisons,seeds,hashes):
    require(all(v.shape==(len(seeds), n) for v in flags.values()))
    scores = {k:dict(exact=int((v==2).sum()),strict=int((v>0).sum())) for k,v in flags.items()}
    result = dict(layouts=n, scores=scores,seeds=seeds,sources=hashes,
                  pairs=[dict(baseline=i,tested=j,**paired(flags[i],flags[j])) for i,j in comparisons])
    if bank is not None:
        selected = flags[comparisons[0][1]]
        counts = {}
        for key,z in (("exact",2),("strict",1)):
            available = bank.max(-1)>=z
            chosen = selected>=z
            require(not (chosen & ~available).any())
            counts[key] = dict(available=int(available.sum()), returned=int(chosen.sum()),
                               absent=int((~available).sum()), overlooked=int((available & ~chosen).sum()))
        result["reader"] = counts
    return result


def ebr(root, cohort):
    fresh = cohort=="robustness"
    src = "robustness" if fresh else "official_eval"
    meta = json.loads((HERE.parent/src/"evidence/maze.json").read_text())
    folder = root/cohort/"maze/jobs"/meta["job"]
    data = read_arrays(folder/"outcomes.npz",meta["outcomes_sha"])
    n = meta["natural"]["n"] if fresh else meta["n"]
    require(n==(3072 if fresh else 1000) and meta["seeds"]==[17,53])
    outcomes = table(data["exact"],data["strict"])
    require(outcomes.shape==(2,meta["n"],len(meta["columns"])))
    flags = {k:outcomes[:,:n,meta["columns"].index(k)] for pair in COMPARISONS for k in pair}
    bank = None
    if fresh:
        bank = table(data["archive_exact"],data["archive_strict"])[:,:n,:]
        require(bank.shape==(2,n,24))
    return audit(flags,bank,n,COMPARISONS,meta["seeds"],{meta["job"]:meta["outcomes_sha"]})


def fprm():
    folder = HERE.parent/"family_transfer/evidence"
    sources = json.loads((folder/"report.json").read_text())["sources"]
    config = sources["config"]
    require(config["clocks"] == [100,400] and config["seeds"] == [17,53,79,107])
    hashes = {h["job"]:h["groups_sha"] for h in sources["halves"]}
    halves = [read_arrays(folder/"jobs"/job/"groups.npz",digest) for job,digest in hashes.items()]
    bank = np.concatenate([table(d["exact"],d["strict"])[:,1,:] for d in halves])
    indices = np.concatenate([d["choice"][:,1] for d in halves])
    require(bank.shape==(8192,8) and indices.shape==(8192,len(config["methods"]),4))
    comparisons = [("consensus","no_energy"),("identity","no_energy")]
    flags = {name:np.take_along_axis(bank,indices[:,config["methods"].index(name)],axis=1).T
             for pair in comparisons for name in pair}
    require((flags["identity"]==bank[:,0]).all() and (flags["consensus"]==flags["consensus"][0]).all())
    return audit(flags,np.broadcast_to(bank,(4,*bank.shape)),8192,comparisons,config["seeds"],hashes)


def compute(root):
    return dict(order=ORDER, public=ebr(root,"official"), fresh=ebr(root,"robustness"), transfer=fprm())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root",type=Path)
    result = compute(parser.parse_args().archive_root)
    (HERE/"evidence/transitions.json").write_text(json.dumps(result,indent=2)+"\n")
