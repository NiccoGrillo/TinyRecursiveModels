"""Evaluate the locked choices without any model or access to the private bank."""
from pathlib import Path
from itertools import combinations
from datetime import datetime
import gzip
import json
import numpy as np
from .report import FILES,HERE,digest,membership

SEEDS = (17,47,83)
RIVALS = ("parent","leader","runner","add","unordered","impact")
SITES = np.array(list(combinations(range(4),2)))
DRAWS = np.random.default_rng(14128).multinomial(192,np.full(192,1/192),10000)


def load():
    membership()
    events,jobs = [],{}
    for k in ("audit","bank","testbank","fit","eval"):
        r = json.loads((FILES/f"{k}-cluster.json").read_text())
        for name,value in r["hashes"].items():
            assert digest(FILES/name)==value
        for key,v in r["jobs"].items():
            assert key not in jobs
            jobs[key] = v
            if v["allocated_seconds"]:
                for s,t in ((1,"start_utc"),(-1,"end_utc")):
                    events.append((datetime.fromisoformat(v[t]),s))
    current = peak = 0
    for _,count in sorted(events):
        current += count
        peak = max(peak,current)
    assert peak<=5 and current==0 and max(j["cap_minutes"] for j in jobs.values())<=600
    hours = sum(v["allocated_seconds"] for v in jobs.values())
    meta = dict(allocated_seconds=hours,peak_jobs=peak,job_count=len(jobs))
    table = [json.loads((FILES/f"bank-{i}.json").read_text()) for i in range(4)]
    test = json.loads((FILES/"testbank-0.json").read_text())
    fits = [json.loads((FILES/f"fit-{i}.json").read_text()) for i in range(3)]
    result = json.loads(gzip.decompress((FILES/"eval-0.json.gz").read_bytes()))
    for r in table+[test]+fits:
        for name,value in r["sources"].items():
            assert digest(HERE/name)==value,name
    assert [r["seed"] for r in fits]==list(SEEDS)
    def jobids(name):
        return ",".join(k.split("/")[0] for k in json.loads((FILES/f"{name}-cluster.json").read_text())["raw"])
    assert jobids("fit")==result["fits"] and result["bank"]==jobids("testbank")
    assert all(r["sources"]==result["check"] and r["bank"]==jobids("bank") for r in fits)
    for k,files in (("train",table),("cal",table),("test",[test])):
        parts = [q["parts"][k] for q in files]
        meta[k] = dict(parents=sum(p["n"] for p in parts),macros=sum(p["paid"] for p in parts),
                      histories=sum(sum(p["stages"]) for p in parts),
                      by_stage=np.sum([p["stages"] for p in parts],0).tolist())
    assert len(result["index"])==meta["test"]["histories"]
    meta["parameters"] = fits[0]["models"]["joint"]["params"]
    meta["peak_bytes"] = max(v["peak_cuda"] for v in table+[test]+fits+[result])
    meta["fit"] = {}
    for arm in (*RIVALS,"joint"):
        runs = [r["models"][arm] for r in fits]
        for r in runs:
            assert r["swap_equal"] and min(r["grad"].values())>0 and min(r["cast_change"].values())>0
            assert r["n"]==meta["train"]["histories"] and r["cal"]==meta["cal"]["histories"]
            assert r["params"]==meta["parameters"] and len(r["curve"])==20
            assert r["selected"]==1+int(np.argmin([v["error"] for v in r["curve"]]))
        meta["fit"][arm] = dict(epochs=[r["selected"] for r in runs],seconds=sum(r["seconds"] for r in runs),
            steps=[r["steps"] for r in runs],baseline=[r["initial"]["error"] for r in runs],
            error=[r["curve"][r["selected"]-1]["error"] for r in runs],
            curve=np.mean([[c["error"] for c in r["curve"]] for r in runs],axis=0).tolist())
    return result,meta


def contrast(pool,diff,mask=None):
    """Seed by original contrast, averaged within original. Resample complete pools."""
    if mask is None:
        mask = np.ones(len(pool),bool)
    n = np.bincount(pool,weights=mask,minlength=192)
    if n.sum()==0:
        return None
    h = np.bincount(pool,weights=diff.mean(0)*mask,minlength=192)
    num = np.einsum("ij,j->i",DRAWS,h)
    den = np.einsum("ij,j->i",DRAWS,n)
    keep = den>0
    return dict(n=int(n.sum()),pp=float(100*h.sum()/n.sum()),
               seed_pp=(100*diff[:,mask].mean(1)).tolist(),
               pos=(diff[:,mask]>1.e-7).sum(1).tolist(),neg=(diff[:,mask]< -1.e-7).sum(1).tolist(),
               ci=np.quantile(100*num[keep]/den[keep],[.025,.975]).tolist())


def policy_values(reward,action):
    idx = np.arange(len(reward))
    achieved = reward[idx,action]
    opposite = reward[idx,np.where(action>=4,action^1,action)]
    blind = (achieved+opposite)/2
    return achieved,blind,achieved-blind


def split_early(moves):
    """evaluate.py emits the early head for joint, crossed and zero inside each seed."""
    moves = dict(moves)
    if "joint_early" in moves:
        records = moves.pop("joint_early")
        assert len(records)==3*len(SEEDS)
        for i,k in enumerate(("joint_early","cross_early","zero_early")):
            moves[k] = records[i::3]
    assert all(len(v)==(1 if k=="mass" else 3) for k,v in moves.items())
    return moves


def compare(r):
    ids = np.asarray(r["index"])
    pools = ids//64
    n = len(ids)
    assert np.unique(ids).size==n and min(ids)>=0 and max(ids)<12288
    y = np.asarray(r["outcome"],float)
    assert y.shape==(n,16,3) and np.isin(y,[0.,1.]).all()
    reward = y.mean(2)
    free = ~np.asarray(r["prior"],bool)
    hit = np.asarray(r["included"],int)
    counts = hit[:,SITES].sum(2)
    two = reward[:,4:].reshape(n,6,2)
    oracle = reward.max(1)
    oracle_pair = reward[:,4:].max(1)
    oracle_single = reward[:,:4].max(1)
    result = dict(n=n,no_prior=int(free.sum()),switchable=int((np.ptp(reward,axis=1)>0).sum()),
            fixed=reward.mean(0).tolist(),oracle=float(oracle.mean()),
            oracle_single=float(oracle_single.mean()),oracle_double=float(oracle_pair.mean()),
            oracle_pair_strict=int((oracle_pair>oracle_single).sum()),
            exact_first_by_action=y[:,:,0].sum(0).tolist(),policies={},joint_minus={},
            hit_counts=np.bincount(counts[free].ravel(),minlength=3).tolist())
    moves = split_early(r["moves"])
    moves["repeat"] = [dict(action=np.zeros(n,int),orientation=np.zeros((n,6),int))]
    selected,orient,choices = {},{},{}
    for key,models in moves.items():
        a = np.array([z["action"] for z in models])
        o = np.array([z["orientation"] for z in models])
        assert a.shape==(len(models),n) and o.shape==(len(models),n,6)
        assert np.isin(o,[0,1]).all() and (a>=0).all() and (a<16).all()
        choices[key] = a
        selected[key] = policy_values(reward,a)
        raw = y[np.arange(n),a]
        gain = (o-.5)*(two[:,:,1]-two[:,:,0])[None]
        orient[key] = gain
        result["policies"][key] = dict(exact=raw.sum(1).astype(int).tolist(),
                mean=float(raw.mean()),per_seed=raw.mean((1,2)).tolist(),free=float(raw[:,free].mean()),
                double=(a>=4).mean(1).tolist(),freq=np.bincount(a.ravel(),minlength=16).tolist(),
                orient=contrast(pools,gain.mean(2),free))
    for k,(utility,base,pair) in selected.items():
        if k=="joint":
            continue
        joint,jbase,jpair = selected["joint"]
        delta = joint-utility
        assert np.allclose(jbase-base+jpair-pair,delta)
        raw = y[np.arange(n),choices["joint"]]-y[np.arange(n),choices[k]]
        diff = orient["joint"]-orient[k]
        stats = dict(all=contrast(pools,delta),free=contrast(pools,delta,free),
                   sites=contrast(pools,jbase-base),pairing=contrast(pools,jpair-pair),
                   forced=contrast(pools,diff.mean(2),free),
                   paired_by_horizon=[contrast(pools,raw[:,:,i]) for i in range(3)],
                   no_true_pair={})
        for i in range(3):
            use = (counts==i)&free[:,None]
            stats["no_true_pair"][str(i)] = contrast(pools,(diff*use).sum(2)/use.sum(1).clip(1),
                                                         use.any(1))
        result["joint_minus"][k] = stats
    checks = result["joint_minus"]
    targets = (*RIVALS,"cross","zero","repeat","mass","predicted")
    passed = all(checks[k]["all"]["ci"][0]>0 for k in targets)
    passed &= all(min(checks[k]["all"]["seed_pp"])>0 for k in RIVALS)
    orientation = all(checks[k]["forced"]["ci"][0]>0 for k in ("parent","add"))
    result["gate"] = dict(utility=bool(passed),forced=orientation,binding=bool(passed and orientation))
    result["examples"] = {}
    for k in ("parent","add","repeat"):
        diff = selected["joint"][0]-selected[k][0]
        for label,sign in (("win",1),("loss",-1)):
            where = np.flatnonzero(free&((sign*diff)>0).all(0))
            example = dict(n=len(where))
            if len(where):
                i = int(where[0])
                example.update(index=int(ids[i]),actions={a:choices[a][:,i].tolist() for a in ("joint",k)},
                             exact=y[i].astype(int).tolist())
            result["examples"][k+"_"+label] = example
    return result


if __name__=="__main__":
    r,meta = load()
    out = compare(r)
    out.update(meta=meta)
    (FILES/"learned-report.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("gate",out["gate"],"histories",out["n"],"eligible",out["no_prior"])
    print({k:round(v["mean"]*100,3) for k,v in out["policies"].items()})
