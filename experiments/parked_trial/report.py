"""Audit the saved-state comparison from per-original outcomes and timing records."""
import hashlib
import json
import numpy as np

from experiments.consequence_reader.report import (
    membership as earlier, contrast, totals, TRM, REPAIR, READER, W, B, N, read, sha, resources
)
from .evaluate import provenance, BASE, HERE, CORE, charges, timers
from .policy import END, ALL, FIXED, SPECIAL, JOINT, TYPES, SEEDS, rule

E = HERE/"evidence"
GROUPS = (*FIXED,*SPECIAL,*TYPES)
PAIRS = (("keep","paired"),("keep","live"),("proxy","plain"),("reverse","base"),("rotate","base"))


def name(k,s):
    return f"{k}-{s}" if k in TYPES else k


def membership():
    earlier()
    meta = read(HERE/"cohort.json")
    assert meta["generator"]==sha(HERE/"inputs.py")
    assert meta["ids"]==sha(HERE/"ids.json.gz")
    ids = read(HERE/"ids.json.gz")["revisit"]
    assert len(set(ids))==len(ids)==meta["n"]==N
    assert hashlib.sha256("".join(ids).encode()).hexdigest()==meta["order"]
    prev = HERE.parent/"consequence_reader"
    assert sha(prev/"cohort.json")==meta["effects"] and sha(prev/"ids.json.gz")==meta["effect_ids"]
    assert meta["prefix"]==read(prev/"cohort.json")["source"] and meta["cut"]==1073240
    blocked = set()
    for path in (prev/"ids.json.gz",*(HERE.parent/k/"ids.json.gz" for k in
            ("released_digits","symbol_pairing","live_pairing","recurrent_repair")),
            *(HERE.parent/"recurrent_repair"/(k+".json.gz") for k in ("replica","controls"))):
        d = read(path)
        blocked.update(d if isinstance(d,list) else set.union(*map(set,d.values())))
    assert len(blocked)==811008 and blocked.isdisjoint(ids)


def load():
    meta = read(E/"evaluate-cluster.json")
    assert meta["base_revision"]==BASE and len(meta["jobs"])==5
    assert list(meta["jobs"])==[j.split("/")[0] for j in meta["raw"]]
    records = []
    code = provenance()
    for i,f in enumerate(meta["raw"].values()):
        assert sha(E/f)==meta["hashes"][f]
        d = read(E/f)
        assert d["base_revision"]==BASE and d["sources"]==code
        assert d["device"]=="NVIDIA GH200 120GB" and d["mode"]==i and d["matched_old"]
        assert d["checkpoint"]=="20e9dc7ebf83b9b41a8b3f58f5fd94ee3a7eb0b0d245bdeeb14e2f1488d1daaf"
        assert d["config"]=="811e64a1fa2e923e601791339b736bb3bab8bd350778ba116908d7965c021777"
        assert d["warmup"]==list(JOINT[i::5]) and len(d["waves"])==16
        records.extend(d["waves"])
    assert [w["wave"] for w in records]==list(range(W))
    return records,resources(dict(evaluate=meta["jobs"]))


def block(w,k):
    return w[k] if k in SPECIAL else w["joint"]


def row(w,k):
    return block(w,k)["policies"][k]


def check(w):
    j = w["wave"]
    assert w["parity"] and set(w["joint"]["policies"])==set(JOINT)
    desired = np.random.default_rng(34961+j).permutation(("all",*timers(j))).tolist()
    assert w["order"]==desired==list(w["timing"])
    for k in ("joint",*SPECIAL):
        group = w[k]
        perm = np.array(group["perm"])
        assert np.array_equal(np.sort(perm),np.arange(B))
        if k in ("joint","parallel"):
            assert np.array_equal(perm,np.arange(B))
        assert group["first"]==w["joint"]["first"]>=group["second"]
        if k in ("parallel","both"):
            assert group["first"]==group["second"]
        else:
            assert group["second"]==w["joint"]["second"]
    assert w["both"]["perm"]==w["balanced"]["perm"]
    for k in ALL:
        p,g = row(w,k),block(w,k)
        w0 = np.asarray(p["work"])
        assert w0.shape==(B,) and w0.min()>=6 and w0.max()<=126
        assert ((w0[g["perm"]].reshape(-1,64).sum(1))<=1024).all()
        assert np.all(((w0-6)%4==0)|((w0==8)&(k not in ("both","parallel"))))
        assert (w0>=8).sum()==g["first"] and (w0>=10).sum()==g["second"]
        assert np.array_equal(np.where(w0>=18)[0],g["ids"])
        assert len(p["correct"])==B and set(p["correct"])<={0,1}
        assert len(p["early"])==len(g["ids"])
        assert np.all(np.asarray(p["early"])<=
                      (np.asarray(g["prior"],bool)|np.asarray(p["early_hit"],bool).any(1)))
        late = p["late"]
        if late is None:
            assert not (w0>=END).any()
        else:
            ids = late["ids"]
            assert np.array_equal(np.where(w0>=END)[0],ids)
            assert np.array(late["exact"]).shape==np.array(late["duplicate"]).shape==(len(ids),2)
            assert np.all(np.asarray(late["post"])<=
                          (np.asarray(late["prior"],bool)|np.asarray(late["exact"],bool).any(1)))
            ended = w0[ids]==END
            assert np.all(np.asarray(late["retired"])<=ended)
            assert np.array_equal(np.array(late["post"])[ended],np.array(p["correct"])[ids][ended])
        if k in w["timing"]:
            t = w["timing"][k]
            assert t["seconds"]>0 and t["extra_bytes"]>0
            c = t["charges"]
            assert charges(w0,k)=={f:v for f,v in c.items() if f!="saved_state_bytes"}
            assert (c["saved_state_bytes"]>0)==(rule(k)[1] not in ("ordinary","live"))
            assert c["steps"]>=w0.sum()
    for s in SEEDS:
        for a,b in PAIRS:
            u,v = [row(w,name(k,s)) for k in (a,b)]
            for f in ("proposal","early","early_hit"):
                assert u[f]==v[f]
            assert np.array_equal(np.minimum(u["work"],END),np.minimum(v["work"],END))
            if u["late"]:
                assert u["late"]["prior"]==v["late"]["prior"]
                assert u["late"]["ids"]==v["late"]["ids"]
                if b=="live":
                    assert u["late"]["edit"]==v["late"]["edit"]


def data_grid(waves,k):
    d = {f:np.zeros((3,W,B),np.int8) for f in
         ("final","early","eligible","visited","prior","hit","post","retired","duplicate","work")}
    for i,s in enumerate(SEEDS):
        key = name(k,s)
        for j,w in enumerate(waves):
            v = row(w,key)
            d["final"][i,j] = d["early"][i,j] = v["correct"]
            d["work"][i,j] = v["work"]
            ids = block(w,key)["ids"]
            d["early"][i,j,ids] = v["early"]
            d["eligible"][i,j,ids] = 1
            r = v["late"]
            if r is not None:
                ids = r["ids"]
                d["visited"][i,j,ids] = 1
                d["hit"][i,j,ids] = np.asarray(r["exact"]).any(1)
                d["duplicate"][i,j,ids] = np.asarray(r["duplicate"]).sum(1)
                for f in ("prior","post","retired"):
                    d[f][i,j,ids] = r[f]
    return d


def recipient_contrast(a,b,draws):
    # Eligibility varies by fit. Weight individual recipient-fit decisions
    # equally and preserve entire waves and seeds in every resample.
    seen = a["visited"]
    assert np.array_equal(seen,b["visited"])
    n = seen.sum((0,2))
    def diff(f):
        d = a[f]-b[f]
        assert not (d*(1-seen)).any()
        wins,loss = totals(d>0),totals(d<0)
        nets = d.sum((1,2))
        by_wave = d.sum((0,2))
        point = 100*nets.sum()/n.sum()
        bootstrap = 100*by_wave[draws].sum(1)/n[draws].sum(1)
        ci = np.percentile(bootstrap,[2.5,97.5])
        return dict(wins=wins,losses=loss,net=nets.tolist(),pp=float(point),
                    ci=ci.tolist(),positive=bool((nets>0).all() and ci[0]>0))
    here = seen.astype(bool)
    end = a["final"]-b["final"]
    through = (a["hit"]>b["hit"])&(a["post"]>b["post"])&(end>0)
    reverse = (a["hit"]<b["hit"])&(a["post"]<b["post"])&(end<0)
    ans = dict(visits=totals(seen),through=totals(through),reverse=totals(reverse),
               recipient_wins=totals((end>0)&here),recipient_losses=totals((end<0)&here),
               outside_wins=totals((end>0)&~here),outside_losses=totals((end<0)&~here))
    for f in ("hit","post","retired"):
        ans[f] = diff(f)
    # No operation can alter an unvisited row unless later work changes.
    assert not ((end!=0)&~here&(a["work"]==b["work"])).any()
    assert not (((end!=0)&~here).reshape(3,W,-1,64).any(3)&
                ~here.reshape(3,W,-1,64).any(3)).any()
    return ans


def clocks(waves,draws):
    summary = {}
    for k in ALL:
        records = [w["timing"][k] for w in waves if k in w["timing"]]
        assert len(records)>=2
        if k not in CORE:
            continue
        assert len(records)==W
        times = np.array([t["seconds"] for t in records])
        def sum_cost(f):
            return sum(t["charges"][f] for t in records)
        work = np.array([row(w,k)["work"] for w in waves])
        logical = (work-6)//4
        parent = 6+4*(logical//2)
        depth = parent+2*((logical+1)//2)+2*((work>=8)&(k not in ("both","parallel")))
        costs = {f:sum_cost(f) for f in ("steps","prior","padded_prior","correction","padded_correction")}
        active = int(work.sum())
        paid = costs["steps"]*TRM+costs["padded_prior"]*REPAIR+costs["padded_correction"]*READER
        delta = {}
        for ref in ("base","paired-101","keep-101","parallel","balanced"):
            d = 1000*(times-np.array([w["timing"][ref]["seconds"] for w in waves]))
            delta[ref] = dict(ms=float(d.mean()),ci=np.percentile(d[draws].mean(1),[2.5,97.5]).tolist(),
                              faster=int((d<0).sum()),shards=d.reshape(5,-1).mean(1).tolist())
        summary[k] = dict(**costs,correct=sum(sum(row(w,k)["correct"]) for w in waves),
            active=active,paid_macs=paid,mean_s=float(times.mean()),delta=delta,
            state_bytes=max(t["charges"]["saved_state_bytes"] for t in records),
            incremental=max(t["extra_bytes"] for t in records),mean_rounds=float(depth.mean()),
            max_rounds=int(depth.max()),max_parent=int(parent.max()))
    return summary


def examples(waves,grid):
    a = grid["keep"]
    results = {}
    for k in ("paired","base","live","proxy"):
        b = grid[k]
        seen = a["visited"][0].astype(bool)
        def both(d):
            return (d["hit"][0]==1)&(d["post"][0]==1)&(d["final"][0]==1)
        for tag,test in (("gain",both(a)&(b["final"][0]==0)),("loss",both(b)&(a["final"][0]==0))):
            ids = np.flatnonzero(seen&test)
            if not len(ids):
                continue
            index = int(ids[0])
            wave,u = divmod(index,B)
            item = dict(index=index,wave=wave,row=u)
            for key in ("keep","paired","base","live","proxy","plain","reverse","rotate"):
                action = row(waves[wave],name(key,101))
                v = action["late"]
                data = dict(work=action["work"][u],correct=action["correct"][u])
                if v and u in v["ids"]:
                    i = v["ids"].index(u)
                    data.update({field:v[field][i] for field in ("prior","exact","post","retired","duplicate")})
                item[key] = data
            results[k+"/"+tag] = item
    return results


def rebuild():
    membership()
    waves,usage = load()
    for w in waves:
        check(w)
    mask = np.ones((W,B),bool)
    draws = np.random.default_rng(19219).integers(0,W,(10000,W))
    grid = {k:data_grid(waves,k) for k in GROUPS}
    table = {}
    for k,g in grid.items():
        table[k] = {f:totals(a) for f,a in g.items()}
        table[k]["any_repeat"] = totals(g["duplicate"]>0)
        table[k]["both_repeat"] = totals(g["duplicate"]==2)
    def difference(a,b,key="final"):
        return contrast(grid[a][key]-grid[b][key],mask,draws)
    targets = [("keep",k) for k in GROUPS if k!="keep"]
    targets += [("base","parallel"),("balanced","both"),("balanced","base"),("both","parallel"),
                ("proxy","plain"),("proxy","base"),("proxy","balanced"),
                ("reverse","base"),("rotate","base"),("paired","base"),("paired","plain")]
    final = {a+"/"+b:difference(a,b) for a,b in targets}
    early = {k:difference("paired",k,"early") for k in ("base","plain","guesses","second","crossed","unbound","late")}
    direct = {a+"/"+b:recipient_contrast(grid[a],grid[b],draws) for a,b in PAIRS}
    def beats(*rivals):
        return all(final["keep/"+b]["positive"] for b in rivals)
    primary = beats("paired","base")
    state = primary and beats("live") and all(direct["keep/"+k]["hit"]["positive"] for k in ("live","paired"))
    access = primary and beats("proxy","guesses")
    gates = dict(primary=primary,saved_state=state,response_access=access,
        stronger=access and beats("second","crossed","unbound","late"),
        order=primary and beats("reverse"),simple_retry=all(final["proxy/"+k]["positive"] for k in ("plain","base")),
        practical=primary and beats("balanced","both","parallel","rotate"),
        early=all(early[k]["positive"] for k in ("base","plain","guesses")))
    timing = clocks(waves,draws)
    return dict(puzzles=N,summary=table,final=final,early=early,direct=direct,gates=gates,
                timing=timing,examples=examples(waves,grid),resources=usage,
                peak_bytes=max(t["peak"] for w in waves for t in w["timing"].values()))


if __name__=="__main__":
    r = rebuild()
    (E/"report.json").write_text(json.dumps(r,allow_nan=False,indent=2)+"\n")
    print(r["resources"],r["gates"])
    for k,v in r["summary"].items():
        print(k,v["final"],v["visited"],v["hit"])
    for k,v in r["final"].items():
        print(k,v["net"],round(v["pp"],4),np.round(v["ci"],4))
