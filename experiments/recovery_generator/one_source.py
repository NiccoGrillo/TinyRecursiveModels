"""Exploratory one-source comparisons after the registered two-source test."""
import json
import numpy as np

from .recovery_report import (
    EVIDENCE, HALF, INDEX, SEEDS, checked_arrays, compare, ledger, read, require, sha,
)


def followup(root=EVIDENCE):
    original=read(root/"report.json")["test"]
    records,_=ledger(root/"eval",scoring=True)
    require(not original["ledger"]["failed"] and not original["ledger"]["pending"],"evaluation incomplete")
    shards={}
    for job, req in records.items():
        path=root/"eval/jobs"/job
        seed,part=req["seed"],req["args"][0]
        record=read(path/"evaluation.json")
        require((record["seed"],record["part"])==(seed,part) and
                record["groups_sha"]==sha(path/"groups.npz") and
                record["choice_sha"]==sha(path/"decisions.npz"),"wrong receipt")
        shards[seed,part]=checked_arrays(path,HALF,0 if part=="first" else HALF)
    def stack(k):
        return np.stack([np.concatenate([shards[s,p][k] for p in ("first","last")]) for s in SEEDS])
    chosen=stack("strict")
    avail=stack("available")
    action=stack("action")
    failed=~stack("hits")[:,:,INDEX["fixed_0"],:4].any(2)
    require(failed.sum()==sum(original["source_failures"]),"first wave")
    for key,i in INDEX.items():
        require(chosen[:,:,i].sum(1).tolist()==original["rates"][key]["selected_by_seed"],"rate mismatch")
    stats={}
    for left,right in [("single","private"), ("single","fixed_0"), ("single","fixed_2"), ("private","fixed_0")]:
        i,j=INDEX[left],INDEX[right]
        stats[left+"-"+right]=dict(
            strict=compare(chosen[:,:,i],chosen[:,:,j]),
            availability=compare(avail[:,:,i],avail[:,:,j]),
            first_wave_failed=compare(chosen[:,:,i],chosen[:,:,j],failed))
    hist={}
    for k in ("paired","private","single","parallel_private"):
        counts=[np.bincount(a[:,INDEX[k]].ravel(),minlength=3).tolist() for a in action]
        require(np.sum(counts,axis=0).tolist()==original["actions"][k]["counts"],"actions")
        hist[k]=counts
    return dict(note="Exploratory comparisons chosen after scoring. Intervals condition on existing fits. "
                     "Two waves use matched draws. The simultaneous private model has its own ordinary comparator.",
                source=sha(root/"report.json"),seeds=list(SEEDS),layouts=original["layouts"],
                differences=stats,action_counts_by_fit=hist)


if __name__=="__main__":
    result=followup()
    (EVIDENCE/"one_source.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["action_counts_by_fit"])
    for k,d in result["differences"].items():
        print(k,d["strict"],"change in coverage",d["availability"]["change_pp"])
