"""Audit the post hoc tests from published per-original outcomes, without model access."""
import gzip
import json

import numpy as np
from .report import FILES,HERE,B,digest,read,verify,interval,compare,analyze,observe


def load():
    ref,hw,ids = read()
    verify(ref)
    ledger = json.loads((FILES/"stress-cluster.json").read_text())
    for k,v in ledger["hashes"].items():
        assert digest(FILES/k)==v
    pools,hardware = [],[]
    for i in range(4):
        row = json.loads(gzip.decompress((FILES/f"stress-{i}.json.gz").read_bytes()))
        old = json.loads(gzip.decompress((FILES/f"shard-{i}.json.gz").read_bytes()))
        for key in ("shard","device","torch","fresh","checkpoint","config","ids"):
            assert row[key]==old[key]
        for k,v in row["sources"].items():
            assert digest(HERE/k)==v,k
        assert row["checks"]["null"] and row["checks"]["wrapper"]
        hardware.append({k:row[k] for k in ("torch","device","seconds","checks","peak_cuda")})
        pools.extend(row["pools"])
    assert [p["index"] for p in pools]==list(range(B))
    for p,r in zip(pools,ref):
        a,b = p["runs"]["pair"],r["runs"]["pair"]
        assert a["calls"]==b["calls"][-1]
        assert a["depth"]==b["info"]["depth"]
        original = b["checkpoints"][str(len(b["ms"])-1)]
        for key in ("correct","work"):
            assert a[key]==original[key]
        for s in range(3):
            old = r["runs"][f"wide-{s}"]
            new = p["runs"][f"long-{s}"]
            # The first two completed waves must reproduce the registered baseline.
            assert new["cap16"]==old["checkpoints"][str(len(old["ms"])-1)]
            assert new["totals"][:len(old["totals"])]==old["totals"]
            assert (np.diff(new["totals"])%128==0).all() and max(new["peak"])<=528
            assert np.array_equal(new["calls"],16*np.arange(1,len(new["ms"])+1))
        for key,v in p["runs"].items():
            if key=="packed" or key.startswith("long-"):
                assert np.isfinite(v["ms"]).all() and (np.diff(v["ms"])>0).all()
                for j,point in v["checkpoints"].items():
                    assert sum(point["work"])==v["totals"][int(j)]
                    assert max(point["work"])==v["peak"][int(j)]
                continue
            assert a["active"]==v["active"] and a["prefix"]==v["prefix"]
            assert v["ms"]>0 and v["error"]<.01
            assert sum(v["work"])<=1024 and max(v["work"])<=126
            assert len(v["correct"])==len(v["first"])==len(v["work"])==B
            count = np.array([int(k).bit_count() for k in v["offers"]])
            assert np.array_equal(np.array(v["depth"])+4*count,v["work"])
            assert np.array_equal(count>0,v["active"])
    return pools,hardware,ids,ref


def subtotal(a,b,mask):
    d = (a.astype(int)-b.astype(int))*mask
    denominator = mask[:,0].sum(1)
    return dict(gain=(d>0).sum((0,2)).tolist(),loss=(d<0).sum((0,2)).tolist(),
                net=d.sum((0,2)).tolist(),pp=float(100*d.sum(2).mean(1).sum()/denominator.sum()),
                ci=interval(d.sum(2).mean(1),denominator))


def sources(saved,mask):
    """Where the winning answer was first saved. Columns are distinct draw seeds."""
    assert ((saved<=122)|(saved>=127)).all()
    counts = {name:(mask&test).sum((0,2)) for name,test in (
        ("prefix",saved==0),("parent",(saved>=1)&(saved<=120)),
        ("first_pair",(saved==121)|(saved==122)),("later_pair",saved>=127))}
    assert np.array_equal(sum(counts.values()),mask.sum((0,2)))
    return {k:x.tolist() for k,x in counts.items()}


def overlap(first,other,keep):
    """The first pivot is shared, but the two proposals never share a digit."""
    n = other.sum(1)
    valid = keep[:,0]
    won = valid&first[:,0]
    return dict(by_lower_successes=[np.bincount(n[valid&~won],minlength=4).tolist(),
                                    np.bincount(n[won],minlength=4).tolist()],
                shared=int((won&(n>0)).sum()),all_three=int((won&(n==3)).sum()))


def measure(pools,ids,ref):
    def col(kind,key):
        names = ["pair"] if kind=="pair" else [f"{kind}-{s}" for s in range(3)]
        return np.array([[p["runs"][a][key] for a in names] for p in pools])
    serial = np.array([observe(p["runs"]["serial"],None)[0] for p in ref])[:,None]==81
    initial = col("pair","active")
    keep = initial&(col("pair","prefix")!=81)
    out = dict(active=int(initial.sum()),eligible=int(keep.sum()),metrics={},final={},immediate={},
               against_serial={},examples={},source={})
    baseline = col("pair","correct")==81
    first = col("pair","first")==81
    for name in ("pair","other","sign","reset"):
        y = col(name,"correct")==81
        f = col(name,"first")==81
        ms = col(name,"ms")
        out["metrics"][name] = dict(exact=y.sum((0,2)).tolist(),mean=float(y.sum((0,2)).mean()),
            percent=float(100*y.mean()),first=(f&keep).sum((0,2)).tolist(),
            mean_work=float(col(name,"work").mean()),median_ms=float(np.median(ms)),
            p95_ms=float(np.quantile(ms,.95)),peak=int(col(name,"work").max()),
            max_error=float(col(name,"error").max()),calls=float(col(name,"calls").mean()))
        out["against_serial"][name] = compare(y,serial)
        if name=="pair":
            continue
        out["final"][name] = compare(baseline,y)
        out["immediate"][name] = subtotal(first,f,keep)
        out["source"][name] = dict(paired_gains=sources(col("pair","saved"),baseline&~y),
                                 control_gains=sources(col(name,"saved"),y&~baseline))
        for tag,mask in (("retain",baseline[:,0]&~y.any(1)),("lose",~baseline[:,0]&y.all(1))):
            ix = np.flatnonzero(mask)
            example = dict(n=len(ix))
            if len(ix):
                i = int(ix[0])
                u,v = divmod(i,B)
                example.update(i=i,id=ids[i][:16],rows={a:{k:col(a,k)[u,:,v].tolist() for k in
                                 ("work","first","correct")} for a in ("pair",name)})
            out["examples"][name+"_"+tag] = example
    out["first_overlap"] = overlap(first,col("other","first")==81,keep)
    out["preference"] = all(v["ci"][0]>0 and min(v["net"])>0 for v in out["final"].values())
    return out


def race(pools,ref):
    renamed = [{"runs":{k.replace("long-","wide-"):v for k,v in p["runs"].items()}} for p in pools]
    r,y = analyze(renamed,("packed","wide"),1600,("packed",))
    # Here wide denotes up to 32 retries. Show the difference at the old cap as well.
    cap = np.asarray([[p["runs"][f"long-{s}"]["cap16"]["correct"] for s in range(3)]
                      for p in pools])==81
    cap_ms = np.asarray([[v["ms"][min(len(v["ms"])-1,2)] for v in
                          (p["runs"][f"long-{s}"] for s in range(3))] for p in pools])
    r["max_cap16_ms"] = float(cap_ms.max())
    r["late_cap16"] = int((cap_ms>1600).sum())
    timed_cap = np.where((cap_ms<=1600)[:,:,None],cap,y["wide"])
    orig = np.array([observe(p["runs"]["packed"],1600)[0] for p in ref])[:,None]==81
    r["repeat_minus_original_packed"] = compare(y["packed"],orig)
    r["packed_minus_16"] = compare(y["packed"],timed_cap)
    r["over_16_retries"] = compare(y["wide"],timed_cap)
    r["old_cap_exact"] = cap.sum((0,2)).tolist()
    r["flights"] = np.bincount([int(observe(p["runs"][f"long-{s}"],1600)[1][3]/16)-1
                                for p in pools for s in range(3)],minlength=5).tolist()
    return r


def main():
    pools,hardware,ids,ref = load()
    d = dict(hardware=hardware,work=measure(pools,ids,ref),deadline_32=race(pools,ref))
    (FILES/"stress-report.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    print("work",d["work"]["preference"],{k:v["exact"] for k,v in d["work"]["metrics"].items()})
    print("time",{k:v["exact"] for k,v in d["deadline_32"]["metrics"].items()})


if __name__=="__main__":
    main()
