"""Audit the recorded outcomes without loading weights, grids or an accelerator."""
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
FILES = HERE/"evidence"
N = 12288
SIZE = 64
POOLS = N//SIZE
SEEDS = (17,43,107)
SERIAL = ("serial","short","every","priority")
COMPARATORS = (*SERIAL,"early","delay","cycle","depth","bin","shuffle")
SWAPS = ("sites","other")
DRAWS = np.random.default_rng(1315).multinomial(POOLS,np.full(POOLS,1/POOLS),10000)
BITS = np.array([bin(i).count("1") for i in range(64)])


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read():
    run = json.loads((FILES/"cluster.json").read_text())
    for name,value in run["hashes"].items():
        assert value==digest(FILES/name),name
    cohort = json.loads((HERE/"cohort.json").read_text())
    assert cohort["generator"]==digest(HERE/"cohort.py")
    assert len(set(cohort["ids"]))==len(cohort["ids"])==N
    model = json.loads((FILES/"fit.json").read_text())
    assert model["bank"]==digest(FILES/"bank.json")
    assert model["data"]==json.loads((FILES/"bank.json").read_text())
    assert model["data"]["fresh"]==cohort["held_sha"]
    assert model["fit"]==digest(HERE/"fit.py")
    for k,v in model["data"]["sources"].items():
        assert digest(HERE/k)==v
    for s in SEEDS:
        fit = model["seeds"][str(s)]
        assert fit["initial_gradient"]>0 and fit["seed"]==s
        assert min(fit["curve"],key=lambda r:r["error"])["step"]==fit["chosen"]
    records = []
    for i in range(4):
        r = json.loads(gzip.decompress((FILES/f"shard-{i}.json.gz").read_bytes()))
        assert i==r["shard"] and r["ids"]==cohort["ids"][3072*i:3072*(i+1)]
        assert r["fit"]==digest(FILES/"fit.json")
        assert r["columns"]==["correct","work","depth","probe_bits","winner"]
        assert r["device"]==model["data"]["device"] and r["torch"]==model["data"]["torch"]
        for k,v in r["sources"].items():
            assert v==digest(HERE/k),k
        records.append(r)
    return records


def family(table,arm):
    if arm in table:
        return np.repeat(table[arm][:,None],3,1)
    return np.stack([table[arm+"-"+str(s)] for s in SEEDS],axis=1)


def paired(a,b):
    """a and b are bool [original, fit]. All comparisons resample the same pools."""
    assert a.shape==b.shape==(N,3)
    diff = a.astype(int)-b.astype(int)
    by_pool = diff.reshape(POOLS,SIZE,3).sum((1,2))
    bounds = np.quantile(np.einsum("ij,j->i",DRAWS,by_pool),[.025,.975])*(100/(3*N))
    return dict(pp=float(100*diff.mean()),ci=bounds.tolist(),gain=(diff>0).sum(0).tolist(),
                loss=(diff<0).sum(0).tolist(),net=diff.sum(0).tolist(),
                pools=[int(f.sum()) for f in (by_pool>0,by_pool==0,by_pool<0)])


def check(a,capacity,exit6,first):
    n,w,d,mask,pick = a.T
    assert a.shape==(N,5) and ((0<=n)&(n<=81)).all()
    assert ((w<=30)&(d>=6)&(d<=w)).all()
    assert w.reshape(-1,SIZE).sum(1).max()<=6*SIZE+4*capacity
    assert ((mask>=0)&(mask<64)).all() and (w==d+4*BITS[mask]).all()
    assert ((pick>=0)&(pick<55)).all()
    assert (w[exit6]==6).all() and (n[exit6]==first[exit6]).all()
    assert (n[pick==0]==first[pick==0]).all()
    use = pick>=25
    assert ((mask[use]>>((pick[use]-25)//5))&1).all()
    assert (pick[~use]+6<=d[~use]).all()
    assert ((mask>>(1+(d-6)//4))==0).all()


def metrics(a,first,deep=None):
    n,w,d,mask,pick = a.transpose(2,0,1)
    solved = n==81
    originally = first[:,None]==81
    def count(b):
        return float(b.sum(0).mean())
    result = dict(exact=solved.sum(0).tolist(),percent=100*solved.mean(),
                  macro=w.mean(),maximum=int(w.max()),depth=d.mean(),max_depth=int(d.max()),
                  untouched=count(w==6),at_cap=count(w==30),deeper16=count(d>16),
                  at30=count(d==30),pairs=count(BITS[mask]),ever_probed=count(mask>0),
                  offers=[count((mask>>i)&1) for i in range(6)],
                  grid_from_trial=count(pick>=25),solved_by_trial=count(solved&(pick>=25)),
                  new_after_six=count(solved&~originally),lost_from_six=count(~solved&originally),
                  depth_hist={str(k):count(d==k) for k in np.unique(d)})
    if deep is not None:
        result.update(absent_from_track=count(solved&(deep[:,None]<0)),
                      missed_on_track=count(~solved&(deep[:,None]>=6)))
    return result


def timing(ms,calls=None):
    assert len(ms)==POOLS and np.isfinite(ms).all() and (ms>0).all()
    m = np.ravel(ms)
    out = dict(mean_ms=m.mean(),median_ms=float(np.median(m)),p95_ms=float(np.quantile(m,.95)),
               per_second=1000*SIZE/m.mean())
    if calls is not None:
        out.update(mean_dispatch=calls.mean(),max_dispatch=int(calls.max()))
    return out

def gather(parts,key,arm):
    return np.concatenate([np.asarray(r[key][arm]) for r in parts])


def cohort(parts,width):
    stats = [r["fixed"][width] for r in parts]
    return {k:np.concatenate([r[k] for r in stats]) for k in
            ("exit","first","first_exact","first_pair","at30")}


def analyze(parts,width,capacity,draws):
    live = width=="live"
    study = cohort(parts,"64" if live else width)
    first,exit6 = study["first"],study["exit"]
    deep = None if live else study["first_exact"]
    blocks = [r["live"] if live else r["fixed"][width]["tables"][str(capacity)] for r in parts]
    table = {k:np.concatenate([np.asarray(b[k]) for b in blocks]) for k in blocks[0]}
    for a in table.values():
        check(a,capacity,exit6,first)
    arms = list(dict.fromkeys(k.split("-")[0] for k in table))
    records = {a:family(table,a) for a in arms}
    exact = {a:x[...,0]==81 for a,x in records.items()}
    desc = {a:metrics(x,first,deep) for a,x in records.items()}
    if live:
        times = {a:gather(parts,"ms",a) for a in table}
        calls = {a:gather(parts,"calls",a) for a in table}
        for a in arms:
            desc[a].update(timing(family(times,a),family(calls,a)))
    comparisons = {}
    for a in ("learn","early","delay","cycle","every","serial","bin","depth"):
        if a not in exact:
            continue
        comparisons[a] = {b:paired(exact[a],v) for b,v in exact.items() if b!=a}
    initial = dict(returned=int(exit6.sum()),errors=int((exit6&(first!=81)).sum()),
                   exact6=int((first==81).sum()))
    result = dict(initial=initial,metrics=desc,comparisons=comparisons)
    if not live:
        assert np.array_equal(deep==6,first==81)
        initial.update(ever=int((deep>=6).sum()),at30=int((study["at30"]==81).sum()),
                       first_after16=int((deep>16).sum()))
        changed = {}
        for arm in ("shuffle","sites","other","early","delay","cycle","bin","depth"):
            delta = records[arm]!=records["learn"]
            changed[arm] = {"work":delta[...,1].sum(0).tolist(),"depth":delta[...,2].sum(0).tolist(),
                            "offers":delta[...,3].sum(0).tolist()}
        result["vs_learned"] = changed
        cuts = {}
        six,pair = first==81,(study["first_pair"]==81).any(1)
        strata = {"open_six_solved":~exit6&six,"open_trial_only":~exit6&~six&pair,
                  "open_neither":~exit6&~six&~pair,"absent_from_serial_6_to_30":deep<0}
        for name,sub in strata.items():
            cuts[name] = dict(n=int(sub.sum()))
            for arm,x in exact.items():
                y = x[sub]
                base = exact["serial"][sub]
                cuts[name][arm] = dict(exact=y.sum(0).tolist(),
                       gain=(y&~base).sum(0).tolist(),loss=(~y&base).sum(0).tolist())
        result["strata"] = cuts
    if live or width=="64":
        for t in (9,16):
            ref = [r["native"][str(t)] for r in parts]
            yes = np.concatenate([np.array(b["correct"])==81 for b in ref])
            outcome = np.repeat(yes[:,None],3,1)
            rec = dict(exact=int(yes.sum()),percent=yes.mean()*100,macro=t,
                **timing(np.concatenate([b["ms"] for b in ref])))
            rec["against_native"] = {k:paired(x,outcome) for k,x in exact.items()}
            result.setdefault("native",{})[str(t)] = rec
    draws[width,str(capacity)] = records
    return result


def decide(reports):
    p = reports["64-48"]["comparisons"]
    wide = ("64-48","32-48")
    def positive(test,vs):
        return all(min(reports[r]["comparisons"][test][vs]["net"])>0 for r in wide)
    lower = [r for r in COMPARATORS if p["learn"][r]["ci"][0]<=0]
    specific = [r for r in SWAPS if p["learn"][r]["ci"][0]<=0]
    signs = all(positive("learn",b) for b in ("serial","early"))
    minimum = p["learn"]["serial"]["pp"]>=.5
    main = minimum and signs and not lower
    early = all(p["early"][b]["ci"][0]>0 and positive("early",b) for b in ("serial","short"))
    compact = {arm:{base:min(reports["live-48"]["comparisons"][arm][base]["net"])>0
                    for base in ("serial","short","every","early","delay","cycle") if arm!=base}
               for arm in ("learn","early")}
    return dict(learned=main,specific=main and not specific,
                early_secondary=early,minimum=minimum,signs=signs,failed_lower=lower,
                failed_content=specific,
                early_vs_finest=p["early"]["every"]["ci"][0]>0 and positive("early","every"),
                compact_direction=compact,
                learned_also_live=main and all(compact["learn"].values()),
                early_also_live=early and all(compact["early"][r] for r in ("serial","short")))


def compare_shapes(base,other):
    stats = {}
    for a,y in other.items():
        x = base[a]
        stats[a] = dict(changed_cell_count=(x[...,0]!=y[...,0]).sum(0).tolist(),
                  changed_exact=((x[...,0]==81)!=(y[...,0]==81)).sum(0).tolist(),
                  changed_offers=(x[...,3]!=y[...,3]).sum(0).tolist(),
                  changed_work=(x[...,1]!=y[...,1]).sum(0).tolist())
    return stats


def examples(parts,main):
    """First in frozen arrival order under each named condition. Counts, never grids."""
    ids = sum([r["ids"] for r in parts],[])
    study = cohort(parts,"64")
    data = {}
    learned,serial,early = [main[k][:,:,0]==81 for k in ("learn","serial","early")]
    for name,condition in (
        ("all_fits_rescue",(learned&~serial&~early).all(1)),
        ("all_fits_lose",(~learned&serial&early).all(1)),
        ("early_only_off_track",early[:,0]&(study["first_exact"]<0)),
        ("early_loses_depth",~early[:,0]&serial[:,0]&(study["first_exact"]>10)),
        ("late_repair",serial[:,0]&(study["first_exact"]>16)),
        ("cycle_rescue",(main["cycle"][:,0,0]==81)&~serial[:,0]&~early[:,0])):
        selected = np.flatnonzero(condition)
        if not len(selected):
            data[name] = dict(available=0)
            continue
        i = int(selected[0])
        data[name] = dict(available=len(selected),i=i,id=ids[i][:16],first=int(study["first"][i]),
                first_exact=int(study["first_exact"][i]),pair=study["first_pair"][i].tolist(),
                outcomes={k:x[i].tolist() for k,x in main.items()})
    return data


def main():
    parts = read()
    rows,results = {},{}
    for width,t in (("64",48),("64",32),("64",64),("32",48),("live",48)):
        results[f"{width}-{t}"] = analyze(parts,width,t,rows)
    primary = rows["64","48"]
    changes = {key:compare_shapes(primary,rows[key,"48"]) for key in ("32","live")}
    data = dict(n=N,pools=POOLS,seeds=SEEDS,bootstrap=10000,bootstrap_seed=1315,
                verdict=decide(results),runs=results,execution_changes=changes,
                examples=examples(parts,primary))
    (FILES/"report.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print(json.dumps(data["verdict"],indent=1))
    for k,out in results.items():
        print(k,{a:v["exact"] for a,v in out["metrics"].items()})


if __name__=="__main__":
    main()
