"""Verify source and data provenance. Paired inference is over original puzzles."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.decision_stability.model import sha256
from .model import ARMS

HERE = Path(__file__).parent
SEEDS = (17,43,107)
ROOT = HERE/"evidence"


def unpack(name,job):
    path = ROOT/(name+".gz")
    assert sha256(path)==job["hashes"][name+".gz"]
    raw = gzip.decompress(path.read_bytes())
    assert hashlib.sha256(raw).hexdigest()==job["raw_hashes"][name]
    return json.loads(raw)


def metric(a,b,weights):
    d = a.astype(float)-b
    sample = np.einsum("ij,j->i",weights,d.mean(1))/len(d)
    return dict(effect=float(d.mean()),ci=np.quantile(sample,[.025,.975]).tolist(),
                by_seed=d.mean(0).tolist(),gains=(d>0).sum(0).tolist(),losses=(d<0).sum(0).tolist())


def bootstrap(n):
    return np.random.default_rng(1313).multinomial(n, np.full(n,1/n),size=10_000).astype(float)


def main():
    job = json.loads((ROOT/"cluster.json").read_text())
    for name,digest in job["hashes"].items():
        assert sha256(ROOT/name)==digest
    bank = ROOT/"bank.json"
    assert json.loads(bank.read_text())["source"]==sha256(HERE/"bank.py")
    raw = {k:unpack(k+"/result.json",job) for k in ARMS}
    bound = raw["bound"]
    index = bound["index"]
    ids = np.array(index["ids"])
    assert list(ids)==json.loads((HERE/"cohort.json").read_text())["ids"] and len(set(ids))==1024
    active = np.array(index["active"])
    n = len(ids)
    six = np.array(index["six"])==81
    controls = bound["controls"]
    wrong = ~np.array(controls["any8"])
    def fill(a):
        outcomes = np.repeat(six[:,None],3,axis=1)
        outcomes[active] = a
        return outcomes
    result = {k:fill((np.array(v)==81)[:,None]) for k,v in controls.items() if not k.startswith("any")}
    result["six"] = fill(six[active,None])
    result["available8"] = fill(~wrong[:,None])
    result["independent_oracle"] = fill(np.array(controls["any_lane"])[:,None])
    chosen = {}
    detail = {}
    for arm,report in raw.items():
        assert report["arm"]==arm and report["bank"]==sha256(bank)
        assert all(sha256(HERE/k)==v for k,v in report["sources"].items())
        chosen[arm] = []
        for seed in SEEDS:
            fit = json.loads((ROOT/arm/f"seed-{seed}.json").read_text())
            check = min(fit["curve"],key=lambda r:(-r["cal_exact"],r["cal_loss"],r["step"]))
            assert fit["chosen"]==check["step"] and fit["seed"]==seed
            assert fit["macro10_gradient"]>0
            chosen[arm].append(fit["chosen"])
        for mode in report["results"]["17"]:
            key = arm if mode=="aligned" else mode
            a = np.stack([np.array(report["results"][str(s)][mode]["rows"]) for s in SEEDS],axis=1)
            assert a.shape==(active.sum(),3,6)
            result[key] = fill(a[...,0]==81)
            detail[key] = dict(last_active=(a[...,1]==81).sum(0).tolist(),
                ever_active=a[...,2].sum(0).tolist(),lost_initial=((a[...,3]==1)&(a[...,0]!=81)).sum(0).tolist(),
                changed_cross=a[...,5].sum(0).tolist())
    subset = np.zeros(n,dtype=bool)
    subset[active] = wrong
    weights = bootstrap(n)
    counts = {k:dict(exact=v.sum(0).tolist(),active=v[active].sum(0).tolist(),wrong=v[subset].sum(0).tolist())
              for k,v in result.items()}
    paired = {k:metric(result["bound"],v,weights) for k,v in result.items() if k!="bound"}
    failed = metric(result["bound"][subset],result["cross"][subset],bootstrap(int(subset.sum())))
    needy = ["serial","equal","confidence","parent","unordered","history","single"]
    passes = paired["serial"]["effect"]>=.02 and all(paired[k]["ci"][0]>0
                             and min(paired[k]["by_seed"])>0 for k in needy)
    binding = passes and paired["cross"]["ci"][0]>0 and failed["effect"]>0
    outside = subset[:,None]&~result["independent_oracle"]&~result["serial"]
    witnesses = outside&result["bound"]&~result["left"]&~result["right"]
    record = dict(n=n,active=int(active.sum()),ready_exact=int(six[~active].sum()),all_wrong=int(subset.sum()),
                  outside=int(outside[:,0].sum()),selected_steps=chosen,counts=counts,details=detail,
                  bound_minus=paired,wrong_bound_minus_cross=failed,accuracy_pass=bool(passes),
                  binding_pass=bool(binding),mean_work=float(6+12*active.mean()),
                  strict_examples=[ids[mask].tolist() for mask in witnesses.T],
                  zero_parent_disagreements=(result["zero"]!=result["parent"]).sum(0).tolist(),
                  posthoc_new_coverage={k:(v&outside).sum(0).tolist() for k,v in result.items()},
                  script=sha256(__file__))
    (ROOT/"report.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    print("Selected",chosen,"active",record["active"],"wrong",record["all_wrong"])
    print({k:v["exact"] for k,v in counts.items()})
    print("Gate",passes,binding,"strict",witnesses.sum(0).tolist())


if __name__=="__main__":
    main()
