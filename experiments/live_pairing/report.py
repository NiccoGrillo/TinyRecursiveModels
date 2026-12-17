"""Audit hashes and reconstruct all live comparisons. Does not execute a network."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from experiments.symbol_pairing.report import membership as previous, read, sha

HERE = Path(__file__).parent
FILES = HERE/"evidence"
N = 49152
WIDTH = 64
SIZE = 1024
WAVES = N//SIZE
SEEDS = (17,47,83)
FIXED = ("single","repeat","current","mixture")
FIT = ("add","first","parent","local_parent","left","right","split","opposite","products","capped")
NAMES = (*FIXED,*(f"{k}-{s}" for k in FIT for s in SEEDS))
TIMED = ("single","repeat",*(f"add-{s}" for s in SEEDS))


def membership():
    meta = read(HERE/"cohort.json")
    assert meta["generator"]==sha(HERE/"cohort.py")
    assert meta["ids"]==sha(HERE/"ids.json.gz")
    ids = read(HERE/"ids.json.gz")
    assert len(set(ids))==len(ids)==meta["n"]==N
    assert sha256("".join(ids).encode()).hexdigest()==meta["order"]
    p = HERE.parent
    assert meta["symbol"]==sha(p/"symbol_pairing/cohort.json")
    assert meta["symbol_ids"]==sha(p/"symbol_pairing/ids.json.gz")
    assert meta["prior_ids"]==sha(p/"released_digits/ids.json.gz")
    assert not set(ids)&set(previous())
    assert not set(ids)&set().union(*read(p/"released_digits/ids.json.gz").values())
    for name in read(p/"released_digits/cohort.json")["previous"]:
        assert not set(ids)&set(read(p/name)["ids"])
    return ids


def parts():
    ledger = read(FILES/"live-cluster.json")
    assert set(ledger["raw"].values())==set(ledger["hashes"])
    assert set(ledger["jobs"])=={k.split("/")[0] for k in ledger["raw"]}
    for index,name in enumerate(ledger["raw"].values()):
        assert sha(FILES/name)==ledger["hashes"][name]
        part = read(FILES/name)
        assert part["shard"]==index and len(part["waves"])==12
        assert part["checkpoint"]=="20e9dc7ebf83b9b41a8b3f58f5fd94ee3a7eb0b0d245bdeeb14e2f1488d1daaf"
        assert part["source"]==read(HERE/"cohort.json")["sha"]
        for k,h in part["sources"].items():
            assert h==sha(HERE/k),k
        yield part


def validate(record):
    data = record["policies"]
    assert set(data)==set(NAMES)
    assert record["parity"] and set(record["timing"])==set(record["order"])=={*TIMED,"all"}
    assert len(record["order"])==len(TIMED)+1
    ids = np.asarray(record["fork"],int)
    assert len(np.unique(ids))==len(ids) and (np.diff(ids)>0).all()
    assert len(ids)>0 and ids.min()>=0 and ids.max()<SIZE
    for k,row in data.items():
        w,d = map(np.array,(row["work"],row["depth"]))
        q = 2 if k=="single" else 4
        assert w.shape==d.shape==(SIZE,)
        assert ((w>=6)&(w<=126)&(d>=6)&(d<=w)).all()
        assert ((w-6)%q==0).all() and (w.reshape(-1,64).sum(1)<=1024).all()
        assert np.array_equal(d,6+((w-6)//(2*q))*q)
        assert np.isin(row["correct"],[0,1]).all() and len(row["correct"])==SIZE
        assert np.isin(row["source"],[0,1,2]).all() and np.isin(row["stop"],[0,1]).all()
        assert (np.asarray(row["winner"])<=w).all()
        if k in TIMED:
            timer = record["timing"][k]
            assert timer["seconds"]>0 and timer["calls"]*WIDTH>=w.sum()
            assert timer["reader_rows"]==(len(ids) if k.startswith("add-") else 0)
        if k=="single":
            continue
        assert np.array_equal(ids,np.flatnonzero(w>=18))
        assert row["pre"]==data["repeat"]["pre"] and row["before"]==data["repeat"]["before"]
        assert np.all(np.asarray(row["post"])>=row["pre"])
        assert len(row["action"])==len(row["after"])==len(row["release"])==len(ids)
        assert np.isin(row["release"],[0,1]).all()
        assert ((np.asarray(row["before"])==1)|np.asarray(row["release"]).any(1)|
                (np.asarray(row["after"])==0)).all()
    assert not any(data["repeat"]["action"])
    for seed in SEEDS:
        def col(key,field="action"):
            return np.array(data[f"{key}-{seed}"][field])
        a = col("add")
        assert ((a>=4)&(a<=15)).all()
        assert np.array_equal(col("capped"),a)
        assert np.array_equal(col("opposite"),a^1)
        assert (col("products")//2==a//2).all()
        assert (col("split")==16+(a-4)//2).all()
        assert (col("capped","work")<=data["repeat"]["work"]).all()
        assert (col("left")<col("right")).all()
        assert np.array_equal(col("capped","after"),col("add","after"))


def estimate(changes,draws):
    assert changes.ndim==2 and changes.shape[1]==N
    wave = changes.mean(0).reshape(WAVES,SIZE).mean(1)
    ci = np.percentile(100*wave[draws].mean(1),[2.5,97.5])
    return dict(pp=float(100*changes.mean()),ci=ci.tolist(),seed_pp=(100*changes.mean(1)).tolist(),
                wins=(changes>0).sum(1).tolist(),losses=(changes<0).sum(1).tolist(),
                net=changes.sum(1).tolist(),positive=bool(ci[0]>0 and changes.sum(1).min()>0))


def main():
    ids = membership()
    records = list(parts())
    assert len(records)==4
    waves = [r for p in records for r in p["waves"]]
    assert [r["wave"] for r in waves]==list(range(WAVES))
    for r in waves:
        validate(r)
    jobs = list(read(FILES/"live-cluster.json")["jobs"].values())
    assert len(jobs)==4
    for j in jobs:
        assert j["state"]=="COMPLETED" and j["code"]=="0:0" and j["cap_minutes"]<=600
        assert "gres/gpu=1" in j["allocation"]
    cost = dict(seconds=sum(j["allocated_seconds"] for j in jobs),
            peak_bytes=max(p["peak_cuda"] for p in records),longest=max(j["allocated_seconds"] for j in jobs),
            actual_steps=WIDTH*(sum(p["warm_calls"] for p in records)+
                  sum(t["calls"] for r in waves for t in r["timing"].values())))
    draws = np.random.default_rng(17121).integers(0,WAVES,(10000,WAVES))
    exposed = np.concatenate([np.array(r["fork"])+r["wave"]*SIZE for r in waves])
    others = np.ones(N,bool)
    others[exposed] = False
    def stack(k,item):
        names = [k] if k in FIXED else [f"{k}-{s}" for s in SEEDS]
        return np.stack([np.concatenate([r["policies"][a][item] for r in waves]) for a in names])
    solved = {k:stack(k,"correct") for k in (*FIXED,*FIT)}
    result = {}
    primary = solved["add"]
    baseline = solved["repeat"]
    for k,a in solved.items():
        row = dict(exact=a.sum(1).tolist(),percent=float(100*a.mean()),
                   work=stack(k,"work").mean(1).tolist(),depth=stack(k,"depth").mean(1).tolist(),
                   over_repeat=estimate(a-baseline,draws),add_minus=estimate(primary-a,draws))
        if k!="single":
            row.update(release=stack(k,"release").any(2).sum(1).tolist(),
                       immediate=stack(k,"after").sum(1).tolist())
        result[k] = row
    tests = dict(primary=["repeat","single"],action=["left","right","split"],
                 learning=["first","parent","local_parent","products","current","mixture"])
    passed = {k:all(result[a]["add_minus"]["positive"] for a in v) for k,v in tests.items()}
    passed["prefer_two_sites"] = passed["primary"] and passed["action"]
    passed["learned_advantage"] = passed["prefer_two_sites"] and passed["learning"]
    work_diff = stack("add","work")-stack("repeat","work")
    assert not work_diff[:,others].any()
    assert not (primary-baseline)[:,others].any()
    immediate = stack("add","after")-stack("repeat","after")
    final = primary-baseline
    future = final[:,exposed]-immediate
    split = dict(exposed=len(exposed),pre_exact=int(stack("repeat","before").sum()),
                 immediate=immediate.sum(1).tolist(),later=future.sum(1).tolist(),
                 spill=final[:,others].sum(1).tolist(),
                 affected_outside=(final[:,others]!=0).sum(1).tolist(),
                 changed_work=(work_diff!=0).sum(1).tolist(),
                 extra_rows=(work_diff>0).sum(1).tolist(),fewer_rows=(work_diff<0).sum(1).tolist(),
                 extra_steps=work_diff.clip(min=0).sum(1).tolist(),
                 withheld_steps=(-work_diff).clip(min=0).sum(1).tolist(),
                 prefix_stops=int((stack("repeat","work")==6).sum()),
                 same_work_net=(final*(work_diff==0)).sum(1).tolist())
    assert np.array_equal(np.array(split["immediate"])+split["later"]+split["spill"],final.sum(1))
    # Post-hoc attribution prompted by the per-original cap and untrained rival.
    missed = (stack("repeat","after")==1)&(stack("add","after")==0)
    simple = stack("current","action")
    checks = dict(missed_repeat=missed.sum(1).tolist(),
              no_extra=(missed&(stack("repeat","work")[:,exposed]==18)).sum(1).tolist(),
              caught_up=(missed&primary[:,exposed].astype(bool)).sum(1).tolist(),
              capped_caught_up=(missed&solved["capped"][:,exposed].astype(bool)).sum(1).tolist(),
              current_crossed=int((simple%2).sum()),
              current_agree=(simple==stack("add","action")).mean(1).tolist(),
              current_vs_single=estimate(solved["current"]-solved["single"],draws))
    timed = {}
    for k in TIMED:
        rows = [r["timing"][k] for r in waves]
        seconds = np.array([q["seconds"] for q in rows])
        timed[k] = dict(median=float(np.median(seconds)),mean=float(seconds.mean()),
                        q=np.quantile(seconds,[.1,.9]).tolist(),
                        padded=sum(q["calls"] for q in rows)*WIDTH/N,
                        calls=float(np.mean([q["calls"] for q in rows])))
    witnesses = {}
    for direction,key in ((1,"gain"),(-1,"loss")):
        ix = np.flatnonzero((final==direction).all(0))
        v = dict(n=len(ix))
        if len(ix):
            i = int(ix[0])
            r = waves[i//SIZE]
            v.update(index=i,id=ids[i][:16],funded=bool(not others[i]),
              trace={k:{field:r["policies"][k][field][i%SIZE] for field in
                      ("correct","winner","work","depth","source")} for k in TIMED})
        witnesses[key] = v
    out = dict(cost=cost,primary=passed,policies=result,timing=timed,split=split,witnesses=witnesses,exploratory=checks)
    (FILES/"report.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(cost,passed,split)
    for k,v in result.items():
        d = v["add_minus"]
        print(k,v["exact"],round(v["percent"],4),round(d["pp"],4),np.round(d["ci"],4))


if __name__=="__main__":
    main()
