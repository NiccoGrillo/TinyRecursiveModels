"""Verify the secondary digit-control runs against the original sealed predictions."""
import argparse
import json
from pathlib import Path
import math

import numpy as np

from . import analyze as a, content, oracle, sudoku as s
from .sudoku import sha, require, save

JOBS={"fresh":9765916,"official":9765919}


def verify(work, sample, previous):
    folder=work/"sudoku/jobs"/str(JOBS[sample])
    expected={"code.txt","actual.slurm","locked.json","flags.npz","frozen.json","done.json"}
    for line in (folder/"receipts.sha256").read_text().splitlines():
        checked,name=line.split()
        require(name in expected and checked==sha(folder/name),"corrupt receipt")
        expected.remove(name)
    require(not expected and sha(folder/"actual.slurm")==sha(a.HERE/"content.slurm"),"batch script")
    require(sha(folder/"code.txt")==sha(a.OUT/"content_stage.sha256"),"source manifest")
    for line in (folder/"code.txt").read_text().splitlines():
        checksum,name=line.split()
        aliases={"evaluate.slurm":"content.slurm","queue.sh":"content.sh"}
        src=(a.HERE.parents[1]/name if "/" in name else a.HERE/aliases.get(name,name))
        require(checksum==sha(src),"changed source "+name)
    done,frozen,lock=(json.loads((folder/(k+".json")).read_text()) for k in ("done","frozen","locked"))
    require(done["frozen"]==lock["frozen"]==sha(folder/"frozen.json") and
            done["locked"]==lock["predictions"]==sha(folder/"predictions.npz") and
            sha(folder/"flags.npz")==done["flags"] and
            sha(folder/"code.txt")==done["code"],"changed seal")
    require(all(done[k]==v for k,v in frozen.items()) and done["job"]==folder.name,"changed conditions")
    for key in ("sample","size","n","order_sha256","test_sha256","files","batch","gpu","torch","numpy",
                "model","model_revision","config","parity","seed","sampler"):
        require(done[key]==previous[key],"mismatched "+key)
    require(done["parity"] and done["shards"]==1 and done["start"]==0 and done["stop"]==done["n"]
            and done["methods"]==list(content.ARMS)==[row["id"] for row in done["rows"]],"cohort")
    require(0<sum(r["seconds"] for r in done["rows"])<=done["elapsed"],"clock")
    for row in done["rows"]:
        require((row["total_steps"],row["depth"],row["module_calls"],row["candidates"])==(26,11,546,6)
                and row["seconds"]>0 and row["n"]==done["n"]
                and math.isclose(1000*row["seconds"]/done["n"],row["ms"]),"deployment budget")
    return folder, done


def shared(control, original, ordinary):
    require(np.array_equal(control[:,[0,1,3,4]],original[:,[0,1,3,4]]),
            "common parents or first child changed")
    if ordinary is not None:
        require(np.array_equal(control[:,[2,5]],ordinary[:,[10,23]]),"unmodified child changed")


def evaluate(sample,work,public):
    masks,strata,audit=oracle.verified_masks(sample,work,public)
    baseline=json.loads((a.OUT/(sample+".json")).read_text())
    folder,meta=verify(work,sample,baseline)
    source=work/"stress.npz" if sample=="fresh" else public/"test.csv"
    _,indices,levels=s.sample_inputs(source,sample)
    n=len(indices)
    y=s.targets(source,sample,indices,n)
    require(np.array_equal(levels,strata),"wrong strata")
    with np.load(folder/"flags.npz",allow_pickle=False) as rec:
        flags=dict(rec)
    require(flags["names"].tolist()==meta["methods"],"wrong ordering")
    results={}
    with np.load(folder/"predictions.npz",allow_pickle=False) as rec:
        for obj in (flags,rec):
            require(np.array_equal(obj["indices"],indices) and
                    np.array_equal(obj["strata"],strata),"changed order")
        for j,row in enumerate(meta["rows"]):
            key=row["id"]
            group,draw=content.ARMS[key]
            bank,chosen=rec["bank_"+key],rec[key]
            require(bank.shape==(n,6,81) and chosen.shape==(n,81) and
                    (bank==chosen[:,None]).all(-1).any(1).all(),"out of bank")
            for shard in baseline["shards"]:
                where=work/"sudoku/jobs"/shard["job"]/"predictions.npz"
                with np.load(where,allow_pickle=False) as prior:
                    shared(bank[shard["start"]:shard["stop"]],prior[f"bank_hybrid{draw}"],
                           prior[f"bank_views{draw}"] if group=="ordinary" else None)
            hit=(chosen==y).all(1)
            any_hit=(bank==y[:,None]).all(-1).any(1)
            require(np.array_equal(hit,flags["exact"][:,j]) and
                    np.array_equal(any_hit,flags["available"][:,j]) and
                    hit.sum()==row["count"] and any_hit.sum()==row["available"],"flag mismatch")
            results[key]=(hit,any_hit,row)
    units=strata if sample=="fresh" else np.zeros_like(strata)
    rows=[]
    for group in content.GROUPS:
        draws=[results[group+str(i)] for i in range(3)]
        actual, available=[np.stack([d[i] for d in draws]) for i in (0,1)]
        if group=="ordinary":
            require(np.array_equal(available,masks["replace_rank2"]),"offline substitution mismatch")
        def compare(v):
            effect=masks["hybrid"].astype(np.int8)-v.astype(np.int8)
            row=a.estimate(effect,units,primary=False)
            row["by_stratum_pp"]=[float(100*effect[:,strata==level].mean()) for level in np.unique(strata)]
            return row
        rows.append(dict(id=group,depth=11,total_steps=26,candidates=6,draws=3,
                         ms=sum(d[2]["ms"] for d in draws)/3,
                         peak_bytes=max(d[2]["peak_bytes"] for d in draws),
                         exact=float(100*actual.mean()),available=float(100*available.mean()),
                         by_draw=(100*actual.mean(1)).tolist(),
                         by_draw_ms=[d[2]["ms"] for d in draws],
                         actual=compare(actual),perfect=compare(available)))
    return dict(job=folder.name,primary_audit=audit,rows=rows,n=n,exploratory=True,
                replayed=True,code=meta["code"],plan=sha(a.HERE/"CONTENT.md"),
                predictions=meta["locked"],receipts=sha(folder/"receipts.sha256"),
                timing="batch 64, synchronized GH200, single draw deployment",
                bootstrap=dict(unit="whole batch",draws=a.DRAWS,seed=a.SEED,level=95),
                additional=oracle.summarize(masks,strata,sample=="fresh"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample",choices=JOBS)
    parser.add_argument("work",type=Path)
    parser.add_argument("public",type=Path)
    args=parser.parse_args()
    data=evaluate(**vars(args))
    save(a.OUT/("content_"+args.sample+".json"),data)
    for row in data["rows"]:
        print(row["id"],row["exact"],row["available"],"ms",row["ms"])
        for name in ("actual","perfect"):
            stats=row[name]
            print(name,stats["delta_pp"],stats["ci95_pp"],stats["by_fit_pp"])
