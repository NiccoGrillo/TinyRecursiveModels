"""Paired estimate of solving decisions. All rankings see only observations to eight."""
import argparse
import gzip
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from experiments.decision_stability.model import sha256
from .learn import ARMS, OBSERVATIONS, SEEDS, load, records, restore
from .roll import HERE


def bootstrap(n):
    rng = np.random.default_rng(1312)
    return rng.multinomial(n, np.full(n,1/n), size=10000).astype(float)


def paired(a,b,weights):
    # Rows are parents. Columns are fits sharing one particular parent.
    d = a-b
    scores = d.mean(1)
    draws = np.einsum("ij,j->i",weights,scores)/len(d)
    return dict(effect=float(d.mean()),ci=np.quantile(draws,[.025,.975]).tolist(),
                by_seed=d.mean(0).tolist(),
                gains=(d>0).sum(0).tolist(),losses=(d<0).sum(0).tolist())


@torch.inference_mode()
def decide(data,models):
    observed = {k:data[k] for k in OBSERVATIONS}
    choices, values = {}, {}
    idx = torch.arange(len(data["conf"]))
    assert torch.allclose(data["conf"],(data["p8"].amax(-1)*(data["x"]==1)[:,None]).sum(-1)/
                          (data["x"]==1).sum(-1,keepdim=True),atol=1.e-6)
    max_diff = 0.
    for arm in ARMS:
        inputs,allowed = records(observed,arm)
        if arm in ("joint","independent"):
            crossed = records(observed,arm,True)[0]
        for seed in SEEDS:
            key = f"{arm}-{seed}"
            net = models[key]
            scores = net(inputs,allowed)[0]
            choices[key] = scores.argmax(1)
            values[key] = scores
            for order in permutations(range(3)):
                # Canonicalize scores before comparing to break ties with the original IDs.
                perm = list(order)
                perm_scores = net(inputs[:,perm],allowed)[0][:,np.argsort(perm)]
                max_diff = max(max_diff,float((scores-perm_scores).abs().max()))
                assert torch.allclose(scores,perm_scores,rtol=1.e-5,atol=1.e-6)
                assert torch.equal(perm_scores.argmax(1),choices[key])
            if arm in ("joint","independent"):
                choices[f"cross-{key}"] = net(crossed,allowed)[0].argmax(1)
    choices["confidence"] = data["conf"].argmax(1)
    choices["unedited"] = torch.zeros_like(idx)
    return choices, values, max_diff


def summarize(rows):
    n = len(rows)
    active = np.array([not r["ready"] for r in rows])
    failed = np.array([not r["ready"] and max(r["at8"])<81 for r in rows])
    weights = bootstrap(n)
    exact = {k:np.array([r["counts"][k]==81 for r in rows],dtype=float) for k in rows[0]["counts"]}
    policies = {k:np.repeat(v[:,None],len(SEEDS),1) for k,v in exact.items()
                if not any(k.endswith("-"+str(s)) for s in SEEDS)}
    for arm in (*ARMS,"cross-joint","cross-independent"):
        policies[arm] = np.stack([exact[f"{arm}-{s}"] for s in SEEDS],axis=1)
    # This is expected success of uniform random continuation for each parent.
    policies["random"] = np.repeat(np.array([np.mean(np.array(r["options"])==81) if not r["ready"]
                         else float(r["counts"]["six"]==81) for r in rows])[:,None],len(SEEDS),1)
    totals = {k:dict(exact=v.sum(0).tolist(),mean=float(v.sum(0).mean()),
                     active=v[active].sum(0).tolist(),all_three_wrong=v[failed].sum(0).tolist())
              for k,v in policies.items()}
    comparisons = {k:paired(policies["joint"],v,weights) for k,v in policies.items() if k!="random"}
    split = {k:paired(policies["equal"],policies[k],weights) for k in ("serial","reset","native18","end")}
    primary = ("serial","equal","confidence","prefix","independent","reset")
    passed = comparisons["serial"]["effect"]>=.02 and all(comparisons[k]["ci"][0]>0
                and min(comparisons[k]["by_seed"])>0 for k in primary)
    split_pass = all(split[k]["ci"][0]>0 for k in ("serial","reset"))
    switches = {}
    for arm in ("joint","independent"):
        switches[arm] = []
        for seed in SEEDS:
            key = f"{arm}-{seed}"
            changed = np.array([r["decision"].get(key)!=r["decision"].get("cross-"+key) for r in rows])
            switches[arm].append(dict(changed=int(changed.sum()),wrong_group=int((changed&failed).sum()),
                gains=int(((exact[key]>exact["cross-"+key]) & failed).sum()),
                losses=int(((exact[key]<exact["cross-"+key]) & failed).sum())))
    strict = []
    for seed in SEEDS:
        k = f"joint-{seed}"
        rival = np.maximum.reduce([exact[name] for name in ("serial","reset","equal","confidence",
                                  f"independent-{seed}",f"incumbent-{seed}",f"cross-{k}")])
        strict.append(dict(gains=[r["id"] for r,flag in zip(rows,failed & (exact[k]>rival)) if flag],
                           losses=[r["id"] for r,flag in zip(rows,failed & (exact[k]<rival)) if flag]))
    attribution = bool(passed and comparisons["incumbent"]["ci"][0]>0
             and comparisons["cross-joint"]["ci"][0]>0 and all(r["wrong_group"] for r in switches["joint"]))
    return dict(n=n,active=int(active.sum()),ready_exact=int(policies["six"][~active,0].sum()),
                all_three_wrong=int(failed.sum()),mean_macros=float(6+12*active.mean()),
                totals=totals, joint_minus=comparisons, equal_minus=split, switches=switches,
                strict_vs_union_on_wrong=strict,primary_pass=bool(passed),equal_split_pass=bool(split_pass),
                binding_pass=attribution)


def ledger(ids,data,choices):
    active = ~data["ready"]
    i = active.nonzero().flatten()
    acc = {"six":data["six"],"native16":data["native16"],"native18":data["end"]}
    for k in ("serial","end"):
        acc[k] = torch.where(active,data[k],data["six"])
    decisions = dict(equal=data["equal"],reset=data["reset"],oracle=data["options"].amax(1),
                     incumbent8=data["at8"].gather(1,data["conf"].argmax(1,keepdim=True)).flatten(),
                     any8=data["at8"].amax(1))
    for k,v in choices.items():
        decisions[k] = data["options"].gather(1,v[:,None]).flatten()
    for k,v in decisions.items():
        acc[k] = data["six"].clone()
        acc[k][i] = v
    rows = []
    j = 0
    for t,uid in enumerate(ids):
        row = dict(id=uid,ready=bool(data["ready"][t]),counts={k:int(v[t]) for k,v in acc.items()},decision={})
        if active[t]:
            row.update(decision={k:int(v[j]) for k,v in choices.items()},
                       options=data["options"][j].tolist(),at8=data["at8"][j].tolist(),
                       confidence=data["conf"][j].tolist(),pivot=int(data["pivot"][j]))
            j += 1
        rows.append(row)
    assert j == len(i)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    info,ids,data = load(args.cache,"fresh")
    assert ids == json.loads((HERE/"cohort.json").read_text())["ids"]
    choices,_,deviation = decide(data,restore(args.cache))
    rows = ledger(ids,data,choices)
    obj = dict(rows=rows, permutation_error=deviation, test=info, fit=sha256(args.cache/"fit.json"),
               source=sha256(__file__), review=sha256(HERE/"REVIEW.md"))
    archive = args.cache/"ledger.json.gz"
    archive.write_bytes(gzip.compress(json.dumps(obj,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    result = summarize(rows)
    result["archive"] = sha256(archive)
    (args.cache/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["active"],result["all_three_wrong"], {k:v["exact"] for k,v in result["totals"].items()})
    print("primary",result["primary_pass"],"fixed",result["equal_split_pass"],"binding",result["binding_pass"])


if __name__=="__main__":
    main()
