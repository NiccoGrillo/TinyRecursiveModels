"""Audit outcomes. NumPy only. Indices in records are ranks, never raw digits."""
from pathlib import Path
import gzip
import json
from hashlib import sha256
from itertools import combinations
import numpy as np

HERE = Path(__file__).parent
FILES = HERE/"evidence"
B = 64
DRAW = np.random.default_rng(14127).multinomial(128,np.full(128,1/128),10000)
PAIRS = np.array(list(combinations(range(9),2)))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def membership():
    m = json.loads((HERE/"cohort.json").read_text())
    assert digest(HERE/"cohort.py")==m["generator"] and digest(HERE/"ids.json.gz")==m["all_ids"]
    names = json.loads(gzip.decompress((HERE/"ids.json.gz").read_bytes()))
    ids = set()
    for part,rows in names.items():
        assert len(rows)==len(set(rows))==m["parts"][part]["n"] and not ids&set(rows)
        assert sha256("".join(rows).encode()).hexdigest()==m["parts"][part]["ids"]
        ids.update(rows)
    for k,v in m["previous"].items():
        p = HERE.parent/k
        assert digest(p)==v and not ids&set(json.loads(p.read_text())["ids"])
    return names


def load():
    ids = membership()["audit"]
    ledger = json.loads((FILES/"audit-cluster.json").read_text())
    pools,hardware = [],[]
    for i in range(4):
        p = FILES/f"audit-{i}.json.gz"
        assert digest(p)==ledger["hashes"][p.name]
        record = json.loads(gzip.decompress(p.read_bytes()))
        assert record["ids"]==ids[2048*i:2048*(i+1)] and record["shard"]==i
        assert record["checks"]["null"] and record["checks"]["wrapper"]
        assert record["checkpoint"]=="20e9dc7ebf83b9b41a8b3f58f5fd94ee3a7eb0b0d245bdeeb14e2f1488d1daaf"
        for k,v in record["sources"].items():
            assert digest(HERE/k)==v
        pools.extend(record["pools"])
        hardware.append({k:record[k] for k in ("torch","device","seconds","peak_cuda","ms")})
    data = {k:np.concatenate([np.asarray(p[k]) for p in pools]) for k in pools[0]}
    assert data["score"].shape==(8192,24) and len(pools)==128
    assert np.array_equal(data["other"]-data["other"][:,2:3],data["fixed"]-data["spoiled"])
    assert np.all(data["correct"]<=data["other"]+data["pivot"]+80-data["blanks"][:,None])
    return data,hardware,ids


def effect(x,mask,scale=1.):
    y = (x*mask).reshape(-1,B).sum(1)
    w = mask.reshape(-1,B).sum(1)
    if w.sum()==0:
        return None
    boot = np.einsum("ij,j->i",DRAW,y)
    denom = np.einsum("ij,j->i",DRAW,w)
    ok = denom>0
    return dict(n=int(w.sum()),mean=float(scale*y.sum()/w.sum()),
                ci=np.quantile(scale*boot[ok]/denom[ok],[.025,.975]).tolist(),
                higher=int((mask&(x>1.e-10)).sum()),lower=int((mask&(x< -1.e-10)).sum()))


def mean(v,mask):
    return (v*mask).sum(1)/mask.sum(1).clip(1)


def paired(score,ok):
    """Coverage and selected success for every pair, symmetrizing order on tied scores."""
    a,b = PAIRS.T
    i,j = 6+a,6+b
    first = score[:,i]>=score[:,j]
    stronger = np.maximum(score[:,i],score[:,j])>score[:,0:1]
    forward = np.where(stronger,np.where(first,ok[:,i],ok[:,j]),ok[:,0:1])
    reverse = np.where(stronger,np.where(score[:,i]>score[:,j],ok[:,i],ok[:,j]),ok[:,0:1])
    covered = ok[:,0:1]|ok[:,i]|ok[:,j]
    return forward,(forward.astype(float)+reverse)/2,covered


def decompose(values,top,ranks):
    a,b = PAIRS.T
    truth = ranks[:,None]
    low = (a[None,:]>=2)&(a[None,:]!=truth)&(b[None,:]!=truth)
    true_low = ((a[None,:]==truth)&(b[None,:]>=2))|((b[None,:]==truth)&(a[None,:]>=2))
    c0,c1 = mean(values,low),mean(values,true_low)
    h = ranks<2
    matched = np.where(h,c1,c0)
    random = values[:,a>=2].mean(1)
    inclusion = (h.astype(float)-(~h)*2/7)*(c1-c0)
    assert np.allclose(matched-random,inclusion)
    return dict(top=top.astype(float),lower=random,matched=matched,c0=c0,c1=c1,
                residual=top-matched,inclusion=inclusion,total=top-random)


def select_serial(score,ok,end):
    idx = np.zeros(len(score),int)
    ar = np.arange(len(score))
    for j in range(1,end+1):
        active = (idx==0) if j==1 else (score[ar,idx]<.98)
        idx = np.where(active&(score[:,j]>score[ar,idx]),j,idx)
    return ok[ar,idx]


def summarize(d):
    rank = d["true_rank"]
    row = np.arange(len(rank))
    wp = np.arange(9)[None]!=rank[:,None]
    high = wp&(np.arange(9)<2)
    low = wp&(np.arange(9)>=2)
    ok = d["correct"]==81
    active = d["active"]
    main = active&~ok[:,0]
    top,selected,cover = paired(d["score"],ok)
    # top follows actual leading-rank-first order. Only control order is randomized.
    pair = decompose(selected,top[:,0],rank)
    oracle = decompose(cover.astype(float),cover[:,0],rank)
    masks = dict(main=main,leading_true=main&(rank==0),runner_true=main&(rank==1),
                 both_wrong=main&(rank>=2),stable=~active,retention=active&ok[:,0],
                 active=active,all=np.ones_like(active))
    def lanes(v,H=high,L=low,start=6):
        released = v[:,start:start+9].astype(float)
        return dict(natural=v[:,2].astype(float),high=mean(released,H),low=mean(released,L),
                    truth=released[row,rank],nearest_low=released[row,L.argmax(1)])
    out = {}
    for key,mask in masks.items():
        r = dict(n=int(mask.sum()))
        for name,value in (("elsewhere",d["other"]),("distant",d["distant"]),("exact",ok),
                           ("pivot",d["pivot"]),("fixed",d["fixed"]),("spoiled",d["spoiled"]),
                           ("held_elsewhere",d["other"]),("held_exact",ok)):
            val = lanes(value,start=15 if name.startswith("held") else 6)
            stats = {k:float(v[mask].mean()) for k,v in val.items()}
            if name in ("elsewhere","distant","exact","held_elsewhere"):
                for k in ("natural","low","nearest_low"):
                    stats["over_"+k] = effect(val["high"]-val[k],mask,100. if name=="exact" else 1.)
            r[name] = stats
        for label,metric in (("reader",pair),("coverage",oracle)):
            r[label] = {k:effect(v,mask,100.) for k,v in metric.items()}
        for name,other in (("natural8",ok[:,2]),("read8",select_serial(d["score"],ok,2)),
                           ("read10",select_serial(d["score"],ok,4)),("native16",ok[:,5])):
            r[name] = dict(exact=int(other[mask].sum()),top_minus=effect(top[:,0].astype(int)-other,mask,100.))
        r["reversed_top_effect"] = float(2*(selected[mask,0]-top[mask,0]).sum())
        r["top_exact"] = int(top[mask,0].sum())
        r["any_exact"] = int((mask&ok[:,6:15].any(1)).sum())
        r["any_wrong_exact"] = int((mask&(ok[:,6:15]&wp).any(1)).sum())
        r["wrong_when_natural_fails"] = int((mask&~ok[:,2]&(ok[:,6:15]&wp).any(1)).sum())
        r["wrong_when_read10_fails"] = int((mask&~select_serial(d["score"],ok,4)&(ok[:,6:15]&wp).any(1)).sum())
        out[key] = r
    H,L = high&d["legal"],low&d["legal"]
    keep = main&H.any(1)&L.any(1)
    vals = lanes(d["other"],H,L)
    out["legal"] = {k:effect(vals["high"]-vals[k],keep) for k in ("low","natural")}
    out["by_rank"] = np.bincount(rank[main],minlength=9).tolist()
    out["decision"] = all(out["main"]["elsewhere"]["over_"+k]["ci"][0]>0
                          for k in ("natural","low"))
    out["examples"] = {}
    for name,pick in (("rescue",main&~ok[:,2]&(ok[:,6:15]&high).any(1)),
                      ("spoil",main&ok[:,2]&~(ok[:,6:15]&high).any(1)),
                      ("both_wrong_rescue",main&(rank>=2)&~ok[:,2]&top[:,0]),
                      ("coverage_missed",main&cover[:,0]&~top[:,0])):
        pos = np.flatnonzero(pick)
        rec = dict(n=len(pos))
        if len(pos):
            i = int(pos[0])
            rec.update(i=i,rank=int(rank[i]),correct=d["correct"][i,:15].tolist(),
                       other=d["other"][i,:15].tolist(),score=d["score"][i,:15].tolist())
        out["examples"][name] = rec
    return out


if __name__=="__main__":
    d,h,ids = load()
    result = summarize(d)
    for rec in result["examples"].values():
        if "i" in rec:
            rec["id"] = ids[rec["i"]][:16]
    result["hardware"] = h
    (FILES/"audit-report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("primary",result["main"]["elsewhere"],"decision",result["decision"])
