"""Audit predeclared decisions on a new set of complete originals. No model calls."""
import hashlib
import json
import numpy as np

from .report import SEEDS, HERE, FILES, W, B, COUNT, TRM, REPAIR, estimate, resources, ledger, read, sha

FIXED = ("current","mean-fixed","omit-current")
LEARNED = ("parent","pooled","other","omit","early","double")
TIMED = ("current","parent-17","double-17","omit-17")
KEYS = (*FIXED,*LEARNED)
TRIAL = ("before","after","covered","pivot")
CONTRASTS = (("parent","current"),("parent","mean-fixed"),("pooled","current"),
             ("pooled","parent"),("current","omit-current"),("parent","omit"),
             ("omit","omit-current"),("parent","other"),("double","parent"),
             ("double","early"),("early","current"),("double","current"))


def membership():
    meta = read(HERE/"replica.json")
    assert meta["generator"]==sha(HERE/"replication_inputs.py")
    assert meta["previous_repair"]==sha(HERE/"cohort.json")
    assert meta["ids"]==sha(HERE/"replica.json.gz")
    previous = set().union(*read(HERE/"ids.json.gz").values())
    previous.update(read(HERE.parent/"live_pairing/ids.json.gz"))
    previous.update(read(HERE.parent/"symbol_pairing/ids.json.gz"))
    previous.update(set().union(*read(HERE.parent/"released_digits/ids.json.gz").values()))
    assert len(previous)==434176
    ids = read(HERE/"replica.json.gz")["replica"]
    assert len(set(ids))==len(ids)==COUNT and previous.isdisjoint(ids)
    assert hashlib.sha256("".join(ids).encode()).hexdigest()==meta["order"]
    return ids


def name(k,seed):
    return k if k in FIXED else f"{k}-{seed}"


def validate(r):
    assert r["parity"] and set(r["order"])==set(r["timing"])=={"all",*TIMED}
    tab = r["policies"]
    assert set(tab)=={name(k,s) for k in KEYS for s in SEEDS}
    for k,item in tab.items():
        w = np.array(item["work"])
        assert w.shape==(B,) and w.max()<=126 and w.min()>=6 and ((w-6)%4==0).all()
        assert (w.reshape(-1,64).sum(1)<=1024).all()
        assert len(item["correct"])==B and np.isin(item["correct"],[0,1]).all()
        skip = k.startswith("omit")
        assert ("start" in item)!=skip
        rows = np.flatnonzero(w>=(14 if skip else 18))
        assert np.array_equal(rows,item["trial"]["ids"])
        if not skip:
            assert item["start"]["ids"]==tab["current"]["start"]["ids"]
            assert np.array_equal(np.flatnonzero(w>=10),item["start"]["ids"])
        for stage in ("start","trial"):
            if stage not in item:
                continue
            q = item[stage]
            n = len(q["ids"])
            for col in TRIAL:
                assert len(q[col])==n and np.isin(q[col],[0,1]).all()
            e = np.asarray(q["exact"],int)
            assert e.shape==(2,n) and np.isin(e,[0,1]).all()
            assert np.all(np.less_equal(q["after"],(e.any(0)|np.asarray(q["before"],bool))))
            if stage=="start":
                marks = 5 if k.startswith(("early-","double-")) else 1
            else:
                marks = 2 if k in FIXED or k.startswith("early-") else 5
            assert q["changes"]==2*n*marks
        if k in TIMED:
            timer = r["timing"][k]
            assert timer["seconds"]>0 and timer["calls"]*64>=w.sum()
            assert timer["aux"]==sum((len(item[t]["ids"])+63)//64 for t in reads(k))
    base = tab["current"]["trial"]["ids"]
    no = tab["omit-current"]["trial"]["ids"]
    assert set(base)<=set(no)
    for s in SEEDS:
        for k in ("parent","pooled","other"):
            assert tab[name(k,s)]["trial"]["ids"]==base
        assert tab[name("omit",s)]["trial"]["ids"]==no
        for field in ("first","first_conf"):
            assert tab[name("parent",s)]["trial"][field]==tab[name("other",s)]["trial"][field]
        assert tab[name("parent",s)]["trial"]["exact"][0]==tab[name("other",s)]["trial"]["exact"][0]
        assert tab[name("early",s)]["start"]==tab[name("double",s)]["start"]


def reads(k):
    if k.startswith("double-"):
        return ("start","trial")
    if k.startswith("early-"):
        return ("start",)
    if k in FIXED:
        return ()
    return ("trial",)


def values(rows,key,field,stage="trial"):
    def extract(k):
        v = np.zeros((W,B),np.int16)
        for j,r in enumerate(rows):
            item = r["policies"][k]
            if field in ("work","correct"):
                v[j] = item[field]
            elif stage in item:
                q = item[stage]
                if field=="used":
                    col = 1
                elif field=="b_only":
                    col = (np.array(q["exact"][1])>np.array(q["exact"][0]))
                elif field=="a":
                    col = q["exact"][0]
                elif field=="b":
                    col = q["exact"][1]
                else:
                    col = q[field]
                v[j,q["ids"]] = col
        return v.ravel()
    if key in FIXED:
        return np.broadcast_to(extract(key),(3,COUNT))
    return np.stack([extract(name(key,s)) for s in SEEDS])


def arm(rows,key):
    exact,work = [values(rows,key,f) for f in ("correct","work")]
    def totals(x):
        return x.sum(1).tolist()
    obs = dict(exact=totals(exact),active=totals(work),reads=[])
    for s in SEEDS:
        k = name(key,s)
        obs["reads"].append(sum(len(r["policies"][k][t]["ids"]) for t in reads(k) for r in rows))
    for stage in ("start","trial"):
        obs[stage] = {f:totals(values(rows,key,f,stage))
                      for f in ("used",*TRIAL,"a","b","b_only")}
    return obs


def latency(rows,draws):
    times,policies = {},{}
    for k in TIMED:
        t = [r["timing"][k] for r in rows]
        sec = np.array([a["seconds"] for a in t])
        times[k] = sec
        active = sum(sum(r["policies"][k]["work"]) for r in rows)
        paid = 64*sum(a["calls"] for a in t)
        aux = sum(len(r["policies"][k][s]["ids"]) for s in reads(k) for r in rows)
        auxpad = 64*sum(a["aux"] for a in t)
        delta = 1000*(sec-times["current"])
        policies[k] = dict(seconds=float(sec.sum()),ms_per_wave=float(1000*sec.mean()),
                  median_ms=float(1000*np.median(sec)),active=active,padded=paid,
                  repair=aux,repair_padded=auxpad,active_macs=active*TRM+aux*REPAIR,
                  paid_macs=paid*TRM+auxpad*REPAIR,per_second=COUNT/float(sec.sum()),
                  delta_ms=float(delta.mean()),ci=np.percentile(delta[draws].mean(1),[2.5,97.5]).tolist())
    return policies

def aggregate(rows):
    assert [r["wave"] for r in rows]==list(range(W))
    for r in rows:
        validate(r)
    draws = np.random.default_rng(18129).integers(0,W,(10000,W))
    mask = np.ones(COUNT,bool)
    success = {k:values(rows,k,"correct") for k in KEYS}
    comparisons = {}
    for a,b in CONTRASTS:
        delta = success[a]-success[b]
        result = estimate(delta,mask,draws)
        result["waves_ahead"] = int((delta.reshape(3,W,B).sum((0,2))>0).sum())
        comparisons[a+"/"+b] = result
    ref = values(rows,"current","work")[0]
    groups = dict(initial=ref==6,first=ref==10,later=ref==14,decision=ref>=18)
    group_counts = {}
    for name,m in groups.items():
        group_counts[name] = dict(n=int(m.sum()))
        for a,b in (("parent","omit"),("current","omit-current"),("double","parent")):
            d = (success[a]-success[b])[:,m]
            group_counts[name][a+"/"+b] = dict(wins=(d>0).sum(1).tolist(),
                     losses=(d<0).sum(1).tolist(),net=d.sum(1).tolist())
    trial = {}
    for field in ("after","a","b","b_only","covered"):
        d = values(rows,"parent",field)-values(rows,"other",field)
        trial[field] = estimate(d,groups["decision"],draws)
    early = {}
    for field in ("after","a","b","b_only","covered"):
        d = values(rows,"double",field,"start")-values(rows,"parent",field,"start")
        early[field] = estimate(d,ref>6,draws)
    def won(a,b):
        return comparisons[a+"/"+b]["positive"]
    gates = dict(replication=won("parent","current") and won("parent","mean-fixed"),
                 first_pair=won("parent","omit"),competing=won("parent","other"),
                 history=won("pooled","parent"),
                 two_rounds=won("double","parent") and won("double","early"))
    return dict(policies={k:arm(rows,k) for k in KEYS},comparisons=comparisons,gates=gates,
                stages=group_counts,pivot=trial,first=early,timing=latency(rows,draws))


def main():
    membership()
    groups = {k:ledger(k)[0] for k in ("bank","train","pilot","evaluate","proposal")}
    groups["replicate"],data = ledger("replicate")
    groups["policy"],checks = ledger("policy")
    assert checks[0]["split"]=="cal" and checks[0]["rows"]==B
    assert set(checks[0]["checks"])=={name(k,s) for k in KEYS for s in SEEDS}
    rows = [r for p in data for r in p["waves"]]
    result = aggregate(rows)
    result["resources"] = resources(groups)
    (FILES/"replication.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for k,data in result["policies"].items():
        print(k,data["exact"],data["active"],data["reads"])
    for k,row in result["comparisons"].items():
        print(k,row["net"],round(row["pp"],4),np.round(row["ci"],4),row["positive"])
    print(result["gates"],result["resources"])


if __name__=="__main__":
    main()
