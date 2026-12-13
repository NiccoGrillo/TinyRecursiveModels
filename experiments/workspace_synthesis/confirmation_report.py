"""Independent parent-level replication. Four computation shards are not four fits."""
import gzip
import hashlib
import json
import math

import numpy as np
from experiments.decision_stability.model import sha256
from .analyze import SEEDS,HERE,ROOT


def draws(n):
    rng = np.random.default_rng(1314)
    for _ in range(20):
        yield rng.integers(0,n,(500,n),dtype=np.int32)


def compare(values, mask=None):
    if mask is not None:
        values = {k:v[mask] for k,v in values.items()}
    keys = list(values)
    a = values["bound"]
    n = len(a)
    differences = np.stack([a.astype(int)-values[k].astype(int) for k in keys],axis=-1)
    totals = differences.sum(1)
    # Integer accumulation keeps true zero endpoints exact before division.
    sums = np.concatenate([totals[idx].sum(1) for idx in draws(n)])/(3*n)
    contrast = {}
    for j,key in enumerate(keys):
        d = differences[...,j]
        contrast[key] = dict(effect=float(d.mean()),ci=np.quantile(sums[:,j],[.025,.975]).tolist(),
                             gains=(d>0).sum(0).tolist(),losses=(d<0).sum(0).tolist(),
                             by_seed=d.mean(0).tolist(),exact=values[key].sum(0).tolist())
    return contrast


def fixed_contrast(a, b, early, failed):
    """Descriptive rival comparison after the primary evaluation. One vote per board."""
    d = a[:,0].astype(int)-b[:,0].astype(int)
    wins,losses = int((d>0).sum()),int((d<0).sum())
    m = wins+losses
    tails = sum(math.comb(m,i) for i in range(min(wins,losses)+1))
    values = np.concatenate([d[idx].mean(1) for idx in draws(len(d))])
    groups = {}
    for k,index in (("ready",early),("available",~early & ~failed),("failed",failed)):
        groups[k] = dict(n=int(index.sum()),split=int(a[index,0].sum()),serial=int(b[index,0].sum()),
                         gains=int((d[index]>0).sum()),losses=int((d[index]<0).sum()))
    return dict(gains=wins,losses=losses,effect=float(d.mean()),
                ci=np.quantile(values,[.025,.975]).tolist(),two_sided_exact_p=min(1.,2*tails/2**m),
                groups=groups)


def main():
    job = json.loads((ROOT/"cluster.json").read_text())
    rows = []
    for i in range(4):
        name = f"confirmation-{i}.json.gz"
        archive = ROOT/name
        assert sha256(archive)==job["hashes"][name]
        buf = gzip.decompress(archive.read_bytes())
        assert hashlib.sha256(buf).hexdigest()==job["jobs"][f"confirm-{i}"]["raw"]
        obj = json.loads(buf)
        assert obj["block"]==i and len(obj["rows"])==1024
        assert all(sha256(HERE/k)==v for k,v in obj["sources"].items())
        for key,digest in obj["checkpoints"].items():
            arm,seed = key.split("-")
            assert json.loads((ROOT/arm/f"seed-{seed}.json").read_text())["checkpoint"]==digest
        rows.extend(obj["rows"])
    ids = [r["id"] for r in rows]
    assert ids==json.loads((HERE/"confirmation.json").read_text())["ids"]
    assert len(set(ids))==4096 and not set(ids).intersection(json.loads((HERE/"cohort.json").read_text())["ids"])
    early = np.array([r["early"] for r in rows])
    failed = np.array([not r["early"] and not r["any8"] for r in rows])
    base = {k:np.repeat(np.array([r["six"]==81 if r["early"] else r[k]==81 for r in rows])[:,None],3,1)
            for k in ("equal","serial","parallel","full")}
    def extract(path,k):
        return np.array([[r["six"]==81 if r["early"] else r[path][f"{k}-{s}"]==81 for s in SEEDS] for r in rows])
    scores = {}
    for path in ("live","regrouped"):
        policies = {k:extract(path,k) for k in ("bound","cross","unordered")}
        policies["zero"] = np.repeat(np.array([r["six"]==81 if r["early"] else r[path]["zero-17"]==81
                                              for r in rows])[:,None],3,1)
        if path=="live":
            policies.update(base)
        scores[path] = dict(all=compare(policies), initial_failures=compare(policies,failed))
    primary = all(scores[k]["all"]["cross"]["ci"][0]>0
           and min(scores[k]["all"]["cross"]["by_seed"])>0 for k in scores)
    specific = primary and scores["live"]["all"]["unordered"]["ci"][0]>0
    application = (scores["live"]["all"]["serial"]["effect"]>=.02 and
                   all(scores["live"]["all"][k]["ci"][0]>0 for k in ("serial","equal")))
    summary = dict(source=sha256(__file__),n=len(rows),exits=int(early.sum()),early_correct=sum(
                   int(r["six"]==81) for r in rows if r["early"]),no_candidate=int(failed.sum()),
                   scores=scores,mean_work=float(6+12*(~early).mean()),primary_pass=primary,
                   information_pass=specific,application_pass=application,
                   descriptive_split_vs_serial=fixed_contrast(base["equal"],base["serial"],early,failed),
                   descriptive_parallel_vs_full=fixed_contrast(base["parallel"],base["full"],early,failed),
                   changed_outcomes={k:(extract("live",k)!=extract("regrouped",k)).sum(0).tolist()
                                     for k in ("bound","cross","unordered")})
    (ROOT/"confirmation-report.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print("exits",summary["exits"],summary["early_correct"],"failed",summary["no_candidate"])
    for kind,record in scores.items():
        print(kind,{k:v["exact"] for k,v in record["all"].items()})
        print("cross",record["all"]["cross"])
    print("passes",primary,specific,application)


if __name__=="__main__":
    main()
