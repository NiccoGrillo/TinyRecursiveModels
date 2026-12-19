"""Audit all computation and rebuild evaluation from archived evidence only."""
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

from experiments.recurrent_repair.report import TRM, REPAIR, resources, read, sha
from experiments.recurrent_repair.control_report import membership as previous
from .common import BASE, HERE, B, sources
from .model import ARMS, FEATURES
from .policy import ALL, FIXED, LEARNED, SERIAL
from .train import FILES, SEEDS, jobs, BATCH
from .evaluate import charges, timers, EXTRA

EVIDENCE = HERE/"evidence"
W = 80
N = W*B
ROWS = (("bank",4,()),("train",5,FILES),("evaluate",5,EXTRA))
READER = 81*9*(2*(FEATURES*32+32*32+4*(32*32+81*32+160*64+64*64+32))+2*(64*32+32))
REFERENCE = ("frozen","guesses","proxy")
PAIRS = ("first","second","winner","mean")
BINDING = ("range","unbound","crossed")


def membership():
    previous()
    ids = read(HERE/"ids.json.gz")
    meta = read(HERE/"cohort.json")
    assert meta["generator"]==sha(HERE/"inputs.py")
    assert meta["ids"]==sha(HERE/"ids.json.gz")
    old = HERE.parent/"recurrent_repair"
    assert meta["controls"]==sha(old/"controls.json")
    assert meta["prefix"]==read(old/"controls.json")["source"]
    blocked = set()
    for path in (old/"ids.json.gz",old/"controls.json.gz",old/"replica.json.gz",
                 HERE.parent/"released_digits/ids.json.gz",HERE.parent/"live_pairing/ids.json.gz",
                 HERE.parent/"symbol_pairing/ids.json.gz"):
        x = read(path)
        blocked.update(x if isinstance(x,list) else set.union(*map(set,x.values())))
    assert len(blocked)==516096
    new = sum(ids.values(),[])
    assert {k:len(v) for k,v in ids.items()}==meta["sizes"]==dict(train=196608,cal=16384,test=N)
    assert len(set(new))==len(new)==meta["n"] and blocked.isdisjoint(new)
    assert hashlib.sha256("".join(new).encode()).hexdigest()==meta["order"]


def ledger(key,n,files):
    ledger = read(EVIDENCE/(key+"-cluster.json"))
    assert ledger["base_revision"]==BASE
    assert list(ledger["jobs"])==[j.split("/")[0] for j in ledger["raw"]]
    records = []
    code = sources(files)
    for i,name in enumerate(ledger["raw"].values()):
        assert sha(EVIDENCE/name)==ledger["hashes"][name]
        d = read(EVIDENCE/name)
        assert d["sources"]==code and d["base_revision"]==BASE
        assert d["mode"]==i and d["device"]=="NVIDIA GH200 120GB"
        if key!="train":
            assert d["checkpoint"]=="20e9dc7ebf83b9b41a8b3f58f5fd94ee3a7eb0b0d245bdeeb14e2f1488d1daaf"
            assert d["config"]=="811e64a1fa2e923e601791339b736bb3bab8bd350778ba116908d7965c021777"
        records.append(d)
    assert len(records)==n
    return ledger["jobs"],records


def table(bank):
    counts = {}
    for key,n in (("train",192),("cal",16)):
        parts = [d["parts"][key] for d in bank]
        waves = [w for p in parts for w in p["waves"]]
        assert [w["wave"] for w in waves]==list(range(n))
        assert all(w["active"]<=min(w["padded"],16*B) and w["first"]>=w["rows"]>0 for w in waves)
        assert all(w["reads"]==w["first"]+w["rows"] for w in waves)
        assert all(p["waves"][0]["parity"] for p in parts)
        counts[key] = dict(rows=sum(p["rows"] for p in parts),failed=sum(p["failed"] for p in parts))
        assert counts[key]["rows"]==sum(w["rows"] for w in waves)
    return counts


def fits(counts,train):
    cases,initial,order = {},{},{}
    for t in train:
        assert t["maps"]==train[0]["maps"] and t["indices"]==train[0]["indices"]
        assert t["frozen"]==train[0]["frozen"]
        assert list(t["models"])==[f"{a}-{s}" for a,s in jobs(t["mode"])]
        for k,r in t["models"].items():
            arm,seed = k.split("-")
            assert k not in cases and initial.setdefault(seed,r["initial_hash"])==r["initial_hash"]
            assert r["n"]==counts["train"]["rows"] and r["cal"]==counts["cal"]["rows"]
            assert r["steps"]==24*((r["n"]+BATCH-1)//BATCH)
            assert min(r["grad"].values())>0 and min(r["cast_change"].values())>0
            check = r["check"]
            assert check["swap"] and check["relabel"]<.01 and check["route_bf16"]>0
            assert (check["private"]==0)==(arm=="late")
            assert check["masked"]==dict(first=1,second=1,guesses=2,proxy=2).get(arm,0)
            curve = r["curve"]
            assert len(curve)==24 and np.isfinite([v["ce"] for v in curve]).all()
            assert r["selected"]==1+int(np.argmin([v["ce"] for v in curve]))
            hashes = [v["order"] for v in curve]
            assert order.setdefault(seed,hashes)==hashes
            row = curve[r["selected"]-1]
            cases[k] = dict(selected=r["selected"],params=r["params"],ce=row["ce"],
                            other=row["other_ce"],changed=row["changed"],pivot=row["pivot_ce"])
    assert set(cases)=={f"{k}-{s}" for k in ARMS for s in SEEDS}
    assert len({v["params"] for v in cases.values()})==1 and len(set(initial.values()))==3
    return dict(models=cases,frozen=train[0]["frozen"])


def check_wave(w):
    joint,serial = w["joint"],w["serial"]
    assert set(joint["policies"])==set(ALL) and set(serial["policies"])=={SERIAL}
    assert set(w["timing"])==set(w["order"])=={"all",*timers(w["wave"])} and w["parity"]
    assert joint["first"]==joint["second"]==serial["first"]>=serial["second"]
    assert set(joint["ids"])<=set(serial["ids"])
    for part in (joint,serial):
        ids = np.asarray(part["ids"])
        n = len(ids)
        assert np.all(np.diff(ids)>0) and n==len(part["prior"])
        assert np.array(part["released"]).shape==(2,n)
        for k,d in part["policies"].items():
            spent = np.array(d["work"])
            assert spent.shape==(B,) and 6<=spent.min()<=spent.max()<=126
            assert (spent.reshape(-1,64).sum(1)<=1024).all()
            assert np.all(((spent-6)%4==0)|((k==SERIAL)&(spent==8)))
            assert np.array_equal(np.flatnonzero(spent>=18),ids)
            assert (spent>=8).sum()==part["first"] and (spent>=10).sum()==part["second"]
            assert len(d["correct"])==B and set(d["correct"])<={0,1}
            e = np.array(d["exact"])
            assert e.shape==(2,n) and np.isin(e,[0,1]).all()
            assert np.all(np.asarray(d["post"])<=(np.asarray(part["prior"],bool)|e.any(0)))
            for f in ("errors","repeated"):
                a = np.array(d[f])
                assert a.shape==(2,n) and 0<=a.min()<=a.max()<=5
            if k in w["timing"]:
                t = w["timing"][k]
                assert t["charges"]==charges(spent,k) and t["seconds"]>0
                assert t["charges"]["steps"]>=spent.sum()
    tab = joint["policies"]
    for field in ("a","release_a"):
        assert tab["frozen"][field]==tab["rotate"][field]
    assert not np.array(tab["avoid"]["repeated"]).any()
    for seed in SEEDS:
        assert not any(tab[f"paired-{seed}"]["changed"]["paired"])

def name(k,s):
    return f"{k}-{s}" if k in LEARNED else k


def contrast(d,mask,draws):
    assert d.shape==(3,W,B) and mask.shape==(W,B)
    d = d*mask[None]
    net = d.sum((1,2))
    subtotal = d.sum(2).mean(0)
    count = mask.sum(1)
    values = 100*subtotal[draws].sum(1)/count[draws].sum(1)
    ci = np.percentile(values,[2.5,97.5])
    return dict(n=int(count.sum()),wins=(d>0).sum((1,2)).tolist(),
                losses=(d<0).sum((1,2)).tolist(),net=net.tolist(),
                pp=100*float(net.mean())/int(count.sum()),ci=ci.tolist(),
                positive=bool(ci[0]>0 and (net>0).all()),
                negative=bool(ci[1]<0 and (net<0).all()),waves_ahead=int((subtotal>0).sum()))


def data_grid(waves,k):
    all_fields = []
    for s in SEEDS:
        tab = {f:np.zeros((W,B),np.int8) for f in ("correct","hit","post","exact_input","repeated")}
        for j,w in enumerate(waves):
            part = w["serial" if k==SERIAL else "joint"]
            row = part["policies"][name(k,s)]
            ids = part["ids"]
            tab["correct"][j] = row["correct"]
            tab["hit"][j,ids] = np.asarray(row["exact"]).any(0)
            tab["post"][j,ids] = row["post"]
            tab["exact_input"][j,ids] = (np.array(row["errors"])==0).any(0)
            tab["repeated"][j,ids] = np.array(row["repeated"]).sum(0)
        all_fields.append(tab)
    return {f:np.stack([v[f] for v in all_fields]) for f in all_fields[0]}


def masks(waves):
    bad = np.zeros((W,B),bool)
    pivot,shared,eligible = (bad.copy() for _ in range(3))
    for j,w in enumerate(waves):
        part = w["joint"]
        ids = part["ids"]
        eligible[j,ids] = True
        bad[j,ids] = ~(np.asarray(part["prior"],bool)|np.asarray(part["released"],bool).any(0))
        a,b = np.array(part["early_errors"])
        assert (np.abs(a-b)<=1).all() and (np.maximum(a,b)>0).all()
        pivot[j,ids] = a==b
        shared[j,ids] = np.maximum(a,b)>1
    return dict(all=np.ones((W,B),bool),eligible=eligible,hard=bad,
                missed_pivot=bad&pivot,shared_error=bad&shared)


def totals(a):
    return a.sum((1,2)).tolist()


def summarize(waves,d,k,mask):
    records = [[w["serial" if k==SERIAL else "joint"]["policies"][name(k,s)]
                for w in waves] for s in SEEDS]
    result = dict(final=totals(d["correct"]),eligible_post=totals(d["post"]),
                  release=totals(d["hit"]),correct_proposal=totals(d["exact_input"]),
                  repeats=totals(d["repeated"]),active=[sum(sum(v["work"]) for v in r) for r in records])
    if k!=SERIAL:
        for f in ("hit","post","correct"):
            result["failed_"+f] = totals(d[f]*mask["hard"][None])
        if "nll" in records[0][0]:
            count = sum(w["joint"]["blanks"] for w in waves)
            result["ce"] = [sum(v["nll"] for v in r)/count for r in records]
    return result


def compare(waves,data,mask,draws):
    a = data["paired"]
    results = {}
    for k,b in data.items():
        if k=="paired":
            continue
        diff = a["correct"]-b["correct"]
        out = dict(final=contrast(diff,mask["all"],draws))
        if k!=SERIAL:
            for field in ("hit","post","correct"):
                out[field] = contrast(a[field]-b[field],mask["hard"],draws)
            for field in ("missed_pivot","shared_error"):
                out[field] = contrast(a["hit"]-b["hit"],mask[field],draws)
            win = ((a["hit"]>b["hit"])&(a["post"]>b["post"])&(diff>0))
            loss = ((a["hit"]<b["hit"])&(a["post"]<b["post"])&(diff<0))
            out["through"] = totals(win&mask["hard"][None])
            out["reverse"] = totals(loss&mask["hard"][None])
            if k not in ("rotate","avoid"):
                changed = np.zeros_like(win)
                for j,w in enumerate(waves):
                    q = w["joint"]
                    for i,s in enumerate(SEEDS):
                        changed[i,j,q["ids"]] = q["policies"][name("paired",s)]["changed"][k]
                out["changed"] = totals(changed)
                assert np.all((a["hit"]==b["hit"])|changed)
                assert np.all((a["post"]==b["post"])|changed)
        results[k] = out
    def better(keys,hit=False):
        return all(results[k]["final"]["positive"] and (not hit or results[k]["hit"]["positive"]) for k in keys)
    primary = better(REFERENCE)
    both = better((*REFERENCE,*PAIRS),True)
    bound = both and better(BINDING,True)
    gates = dict(primary=primary,two_responses=both,identity=bound,
                 interaction=bound and better(("late",),True),
                 recommendation=primary and better(("avoid","rotate",SERIAL)))
    return results,gates


def clocks(waves,draws):
    summaries = {}
    for k in (*ALL,SERIAL):
        timed = [w for w in waves if k in w["timing"]]
        records = [w["timing"][k] for w in timed]
        def amount(field):
            return sum(d["charges"][field] for d in records)
        parts = [w["serial" if k==SERIAL else "joint"]["policies"][k] for w in timed]
        active = sum(sum(p["work"]) for p in parts)
        times = np.array([t["seconds"] for t in records])
        count = len(times)
        assert count>=2
        obs = dict(waves=count,active=active,steps=amount("steps"),prior=amount("prior"),
                correction=amount("correction"),padded_prior=amount("padded_prior"),
                padded_correction=amount("padded_correction"),seconds=float(times.sum()),
                ms=1000*float(times.mean()),exact=sum(sum(p["correct"]) for p in parts),
                active_macs=active*TRM+amount("prior")*REPAIR+amount("correction")*READER,
                paid_macs=amount("steps")*TRM+amount("padded_prior")*REPAIR+amount("padded_correction")*READER)
        if count==W:
            delta = 1000*(times-np.array([w["timing"]["frozen"]["seconds"] for w in waves]))
            obs.update(delta_ms=float(delta.mean()),ci=np.percentile(delta[draws].mean(1),[2.5,97.5]).tolist(),
                       faster=int((delta<0).sum()),shards=delta.reshape(5,-1).mean(1).tolist())
        summaries[k] = obs
    return summaries


def aggregate(test):
    assert set(k for piece in test for k in piece["warmup"])==set(ALL)
    assert all(p["matched_old"] for p in test)
    waves = [w for p in test for w in p["waves"]]
    assert [w["wave"] for w in waves]==list(range(W))
    for w in waves:
        check_wave(w)
    mask = masks(waves)
    draws = np.random.default_rng(18181).integers(0,W,(10000,W))
    data = {k:data_grid(waves,k) for k in (*FIXED,*LEARNED,SERIAL)}
    comparisons,gates = compare(waves,data,mask,draws)
    tab = {k:summarize(waves,d,k,mask) for k,d in data.items()}
    examples = {}
    for w in waves:
        for k,r in w["examples"].items():
            examples.setdefault(k,r)
    return dict(counts={k:int(v.sum()) for k,v in mask.items()},policies=tab,
                comparisons=comparisons,gates=gates,timing=clocks(waves,draws),examples=examples)


def rebuild():
    membership()
    groups,records = {},{}
    for spec in ROWS:
        groups[spec[0]],records[spec[0]] = ledger(*spec)
    counts = table(records["bank"])
    stats = fits(counts,records["train"])
    result = aggregate(records["evaluate"])
    result.update(bank=counts,training=stats,resources=resources(groups),
                  peak_bytes={k:max(d["peak_cuda"] for d in items) for k,items in records.items()},
                  macs=dict(trm=TRM,prior=REPAIR,reader=READER))
    return result


if __name__=="__main__":
    r = rebuild()
    (EVIDENCE/"report.json").write_text(json.dumps(r,allow_nan=False,indent=2)+"\n")
    print(r["counts"],r["gates"],r["resources"])
    for k,v in r["policies"].items():
        print(k,v["final"],v.get("failed_hit"),np.round(v.get("ce",[]),5))
    for k,v in r["comparisons"].items():
        a = v["final"]
        print("paired minus",k,a["net"],round(a["pp"],4),np.round(a["ci"],4),
              "hit",v["hit"]["net"] if k!="serial" else "-")
