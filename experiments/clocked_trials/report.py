"""Audit host deadlines and fixed-work outcomes. NumPy only, no solver inputs or weights."""
from hashlib import sha256
from pathlib import Path
import gzip
import json

import numpy as np

HERE = Path(__file__).parent
FILES = HERE/"evidence"
DEADLINES = (800,1200,1600,2000)
CAPPED = ("serial","pair","single","avoid","response","motion","shuffle","pooled")
CLOCK = ("packed","dense","stream","packed_response","gar","wide")
N = 4096
B = 64
DRAWS = np.random.default_rng(14126).multinomial(B,np.full(B,1/B),10000)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read():
    ledger = json.loads((FILES/"cluster.json").read_text())
    for k,v in ledger["hashes"].items():
        assert digest(FILES/k)==v
    cohort = json.loads((HERE/"cohort.json").read_text())
    assert digest(HERE/"cohort.py")==cohort["generator"]
    ids = cohort["ids"]
    assert len(ids)==len(set(ids))==N
    for old,k in (("replication","replication"),("cohort","adaptive")):
        path = HERE.parent/"adaptive_depth"/(old+".json")
        assert digest(path)==cohort[k] and not set(ids)&set(json.loads(path.read_text())["ids"])
    pools,hardware = [],[]
    for i in range(4):
        r = json.loads(gzip.decompress((FILES/f"shard-{i}.json.gz").read_bytes()))
        assert r["shard"]==i and r["ids"]==ids[1024*i:1024*(i+1)]
        assert r["fresh"]==cohort["held_sha"] and r["checks"]["null"] and r["checks"]["wrapper"]
        assert r["checkpoint"]=="20e9dc7ebf83b9b41a8b3f58f5fd94ee3a7eb0b0d245bdeeb14e2f1488d1daaf"
        assert r["config"]=="811e64a1fa2e923e601791339b736bb3bab8bd350778ba116908d7965c021777"
        for k,v in r["sources"].items():
            assert digest(HERE/k)==v,k
        pools.extend(r["pools"])
        hardware.append({k:r[k] for k in ("torch","device","seconds","checks","peak_cuda")})
    assert [p["index"] for p in pools]==list(range(B))
    assert len({(h["torch"],h["device"]) for h in hardware})==1
    return pools,hardware,ids


def arms(name):
    if name in ("gar","wide","pooled"):
        return [f"{name}-{s}" for s in range(3)]
    return [name]


def verify(pools):
    names = {a for kind in (*CAPPED,*CLOCK,"native") for a in arms(kind)}
    for p in pools:
        assert set(p["runs"])==names
        for a,v in p["runs"].items():
            t = np.asarray(v["ms"])
            calls,total,peak = [np.asarray(v[k]) for k in ("calls","totals","peak")]
            assert len(t)==len(total)==len(calls)==len(peak) and len(t)>0
            assert np.isfinite(t).all() and (t>0).all() and (np.diff(t)>=0).all()
            assert (np.diff(total)>0).all() and (np.diff(calls)>0).all()
            assert (np.diff(peak)>=0).all() and (total<=peak*B).all()
            # Every action between deliveries uses one physical width throughout.
            size,depth = np.diff(total,prepend=0),np.diff(calls,prepend=0)
            assert (size%depth==0).all() and (size//depth<=B*8).all()
            if a.split("-")[0] in CAPPED:
                assert total[-1]<=1024 and peak[-1]<=126
            if a.startswith(("gar-","wide-")):
                assert total[0]==1024 and peak[0]==16 and peak.max()<=272
                assert (total%16==0).all()
                assert np.array_equal(v["info"]["reopen"],p["runs"]["gar-0"]["info"]["reopen"])
            if a.startswith("wide-"):
                assert ((total[1:]-1024)%128==0).all()
            if a=="native":
                assert total.tolist()==[1024] and peak[0]==16
            for index,c in v["checkpoints"].items():
                n,w = np.array(c["correct"]),np.array(c["work"])
                assert len(n)==len(w)==B and (n>=0).all() and (n<=81).all()
                assert w.sum()==total[int(index)] and w.max()==peak[int(index)]
            if a.startswith(("gar-","wide-")) and "0" in v["checkpoints"]:
                assert v["checkpoints"]["0"]["correct"]==p["runs"]["native"]["checkpoints"]["0"]["correct"]


def observe(v,deadline):
    """Stop at last host return. Also retain costs of the first late action."""
    t = v["ms"]
    i = len(t)-1 if deadline is None else int(np.searchsorted(t,deadline,side="right"))-1
    j = min(i+1,len(t)-1)
    if i<0:
        n = [-1]*B
        step,peak,ms,calls = 0,0,0.,0
    else:
        n = v["checkpoints"][str(i)]["correct"]
        step,peak,ms,calls = v["totals"][i],v["peak"][i],t[i],v["calls"][i]
    crossed = i!=j
    return n,[step/B,peak,ms,calls,int(i<0),int(crossed),v["totals"][j]/B,t[j]-ms if crossed else 0.,
              max(t[j]-deadline,0.) if deadline is not None else 0.]


def width(v,deadline):
    end = len(v["ms"]) if deadline is None else int(np.searchsorted(v["ms"],deadline,side="right"))
    if end==0:
        return 0
    size = np.diff(v["totals"][:end],prepend=0)
    depth = np.diff(v["calls"][:end],prepend=0)
    return int((size//depth).max())


def table(pools,name,deadline):
    output = [[observe(p["runs"][a],deadline) for a in arms(name)] for p in pools]
    exact = np.array([[o[0] for o in row] for row in output])==81
    counts = exact.sum((0,2))
    t = np.array([[o[1] for o in row] for row in output]).reshape(-1,9)
    rows = dict(exact=counts.tolist(),mean_exact=float(counts.mean()),percent=float(100*exact.mean()),
         mean_work=float(t[:,0].mean()),peak=int(t[:,1].max()),median_ms=float(np.median(t[:,2])),
         mean_ms=float(t[:,2].mean()),p95_ms=float(np.quantile(t[:,2],.95)),
         calls=float(t[:,3].mean()),max_calls=int(t[:,3].max()),
         max_width=max(width(p["runs"][a],deadline) for p in pools for a in arms(name)),
         missing=int(t[:,4].sum()),crossed=int(t[:,5].sum()),
         samples=len(t),mean_through_next=float(t[:,6].mean()),mean_overrun_ms=float(t[:,8].mean()),
         max_overrun_ms=float(t[:,8].max()))
    return rows,exact


def interval(by_pool,denominator=None):
    """Ratio of resampled totals. All 64 rows from a pool are kept together."""
    if denominator is None:
        denominator = np.full(B,B)
    numer = np.einsum("ij,j->i",DRAWS,by_pool)
    denom = np.einsum("ij,j->i",DRAWS,denominator)
    valid = denom>0
    return np.quantile(100*numer[valid]/denom[valid],[.025,.975]).tolist()


def compare(a,b):
    # The axes are pool, seed and original. A deterministic arm broadcasts along seeds.
    assert a.shape[0]==b.shape[0]==B and a.shape[-1]==b.shape[-1]==B
    diff = a.astype(int)-b.astype(int)
    by_pool = diff.sum(2).mean(1)
    return dict(gain=(diff>0).sum((0,2)).tolist(),loss=(diff<0).sum((0,2)).tolist(),
        net=diff.sum((0,2)).tolist(),pp=float(100*diff.mean()),ci=interval(by_pool),
        pool_signs=[int(x.sum()) for x in (by_pool>0,by_pool==0,by_pool<0)],
        shard_net=by_pool.reshape(4,16).sum(1).tolist())


def analyze(pools,names,deadline,targets):
    stats,answers = {},{}
    for a in names:
        stats[a],answers[a] = table(pools,a,deadline)
    return dict(metrics=stats,comparisons={a:{b:compare(answers[a],v)
                for b,v in answers.items() if b!=a} for a in targets}),answers

def common(pools):
    def stack(k):
        return np.array([p["audit"][k] for p in pools])
    funded = stack("funded")
    keep = funded&~stack("prior")
    n = keep.sum(1)
    y = stack("result")==81
    response,motion = stack("response"),stack("motion")
    assert y.shape==(B,B,4) and response.shape==motion.shape==(B,B)
    def take(rank):
        return np.take_along_axis(y,rank[...,None],axis=-1)[...,0]
    def expected(mask):
        f = ((response[...,None]==np.arange(4))&mask[...,None]).sum(1)/mask.sum(1).clip(1)[:,None]
        return (y*f[:,None,:]).sum(2)
    methods = dict(response=take(response),avoid=y[:,:,0],motion=take(motion),
         rank_shuffle=expected(keep),all_funded_shuffle=expected(funded),coverage=y.any(2))
    ans = {k:(m*keep).sum(1) for k,m in methods.items()}
    contrast = {}
    for k,target in ans.items():
        diff = ans["response"]-target
        contrast[k] = dict(total=float(target.sum()),pp=float(100*diff.sum()/n.sum()),
                              ci=interval(diff,n))
    support = np.bincount(y[keep].sum(1),minlength=5)
    return dict(funded=int(funded.sum()),eligible=int(keep.sum()),
            coverage_histogram=support.tolist(),by_fixed_rank=y[keep].sum(0).tolist(),
            chosen_only=int((keep&take(response)&~take(motion)).sum()),
            motion_only=int((keep&take(motion)&~take(response)).sum()),
            rank=np.bincount(
            response[keep],minlength=4).tolist(),change_motion=int((keep&(response!=motion)).sum()),
            success_by_chosen_rank=[int((keep&take(response)&(response==i)).sum()) for i in range(4)],
            response_minus=contrast)


def audit_scope(pools,work,timed,normal):
    """Descriptive checks added after scoring. Fixed and compact histories can diverge."""
    funded,prior,avail = [np.asarray([p["audit"][k] for p in pools])
                          for k in ("funded","prior","result")]
    live = np.array([observe(p["runs"]["pair"],None)[0] for p in pools])
    assert np.array_equal(live==81,work["pair"][:,0])
    # Buy six, a first pair, four ordinary steps, and the second pair.
    spent = np.array([v["checkpoints"][str(len(v["ms"])-1)]["work"]
                      for v in (p["runs"]["pair"] for p in pools)])
    paid = spent>=18
    keep = funded&~prior
    covered = (avail==81).any(2)&keep
    actual = work["pair"][:,0]
    both = actual|work["single"][:,0]
    assert all(observe(p["runs"][a],1600)[1][5]==0 for p in pools for a in arms("wide"))
    return dict(compact_funded=int(paid.sum()),joint_funded=int((funded&paid).sum()),
            mismatch_pools=int((paid!=funded).any(1).sum()),
            wide_last_ms=max(p["runs"][a]["ms"][-1] for a in arms("wide") for p in pools),
            wide_vs_full_sequential_switches=(timed["wide"]!=normal["gar"]).sum((0,2)).tolist(),
            paired_misses_covered=int((~actual&covered).sum()),
            paired_and_single_misses_covered=int((~both&covered).sum()),
            paired_and_single_misses=int((~both&keep).sum()))


def conclude(report):
    timed = report["clock"]["1600"]["comparisons"]["packed"]
    work = report["work"]["comparisons"]
    def passed(row):
        return row["ci"][0]>0 and min(row["net"])>0
    timed_gains = all(passed(timed[k]) for k in ("gar","wide","stream"))
    cost_gains = all(passed(work["pair"][k]) for k in ("pooled","serial"))
    info = all(passed(work["response"][k]) for k in ("pair","avoid","motion","shuffle"))
    second = report["common"]["response_minus"]["rank_shuffle"]["ci"][0]>0
    return dict(deadline=timed_gains,work=cost_gains,
          paired_clock_over_single=passed(timed["dense"]),
          paired_work_over_single=passed(work["pair"]["single"]),
          response=info and second,second_fork=second,full_policy=info)


def examples(ids,clock,work,pools):
    indicators = {
        "paired_beats_all_wide":clock["packed"][:,0]&~clock["wide"].any(1),
        "wide_beats_paired":~clock["packed"][:,0]&clock["wide"].all(1),
        "paired_beats_all_pooled":work["pair"][:,0]&~work["pooled"].any(1),
        "pooled_beats_paired":~work["pair"][:,0]&work["pooled"].all(1),
        "response_rescue":work["response"][:,0]&~work["pair"][:,0]&~work["motion"][:,0],
        "response_loss":~work["response"][:,0]&work["pair"][:,0]&work["motion"][:,0]}
    out = {}
    for k,mask in indicators.items():
        nonzero = np.flatnonzero(mask)
        row = dict(n=len(nonzero))
        if len(nonzero):
            i = int(nonzero[0])
            group,j = divmod(i,B)
            row.update(id=ids[i][:16],i=i)
            for name,results,deadline in (("clock",clock,1600),("work",work,None)):
                row[name] = {a:v[group,:,j].astype(int).tolist() for a,v in results.items()}
        out[k] = row
    return out


def main():
    pools,hardware,ids = read()
    verify(pools)
    data = dict(n=N,pools=B,bootstrap=10000,bootstrap_seed=14126,hardware=hardware,clock={})
    for d in DEADLINES:
        row,active = analyze(pools,("native",*CLOCK,*CAPPED),d,
                           ("packed","dense","wide","packed_response","pair"))
        data["clock"][str(d)] = row
        if d==1600:
            timed = active
    data["work"],work = analyze(pools,("native",*CAPPED),None,
                                  ("pair","single","pooled","response"))
    data["normal"],normal = analyze(pools,("native","gar"),None,("gar",))
    gate = np.array([p["runs"]["gar-0"]["info"]["reopen"] for p in pools],bool)
    correct = normal["native"][:,0]
    data["gate"] = dict(accepted_right=int((~gate&correct).sum()),accepted_wrong=int((~gate&~correct).sum()),
            rejected_right=int((gate&correct).sum()),rejected_wrong=int((gate&~correct).sum()))
    data["common"] = common(pools)
    # Verify the early-reader denominator and the value of a full retry budget.
    data["retries"] = {}
    for key in ("gar","wide","packed","stream","dense"):
        success = timed[key]
        for label,subset in (("accepted_wrong",~gate&~correct),("rejected_wrong",gate&~correct),
                             ("accepted_right",~gate&correct),("rejected_right",gate&correct)):
            data["retries"].setdefault(key,{})[label] = (success&subset[:,None,:]).sum((0,2)).tolist()
    data["posthoc"] = audit_scope(pools,work,timed,normal)
    data["decision"] = conclude(data)
    data["examples"] = examples(ids,timed,work,pools)
    data["switches"] = {}
    for a in ("response","motion","avoid","shuffle"):
        histogram = np.array([p["runs"][a]["info"]["rank"] for p in pools]).sum(0)
        data["switches"][a] = histogram.tolist()
    (FILES/"report.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print("gate",data["gate"],"decision",data["decision"])
    for k,d in (("1600",data["clock"]["1600"]),("work",data["work"]),("normal",data["normal"])):
        print(k,{a:v["exact"] for a,v in d["metrics"].items()})


if __name__=="__main__":
    main()
