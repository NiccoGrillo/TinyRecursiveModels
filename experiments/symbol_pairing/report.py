"""Regenerate all pairing comparisons from the archived choices. NumPy only."""
from datetime import datetime
import gzip
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
FILES = HERE/"evidence"
PREV = HERE.parent/"released_digits"
SEEDS = (17,47,83)
ARMS = ("parent","add","first","second","marginal","local","swap")
DIRECT = ("coin","leader","equality","trial_sign","motion","mixture","means",
          "joint_local","joint_swap","joint_margin","add_mix")
SITES = np.array(list(combinations(range(4),2)))
SIGNS = np.array([(1,*p) for p in product((-1,1),repeat=3)])
COHERENT = SIGNS[:,SITES[:,0]]*SIGNS[:,SITES[:,1]]


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix==".gz" else path.read_bytes())


def membership():
    meta = read(HERE/"cohort.json")
    assert sha(PREV/"cohort.json")==meta["previous"]
    assert sha(PREV/"ids.json.gz")==meta["prior_ids"]
    assert sha(HERE/"cohort.py")==meta["generator"]
    assert sha(HERE/"ids.json.gz")==meta["ids"]
    ids = read(HERE/"ids.json.gz")
    assert len(set(ids))==len(ids)==meta["n"]==49152
    assert sha256("".join(ids).encode()).hexdigest()==meta["order"]
    assert not set(ids)&set().union(*read(PREV/"ids.json.gz").values())
    for name in read(PREV/"cohort.json")["previous"]:
        assert not set(ids)&set(read(HERE.parent/name)["ids"])
    return ids


def verify(record):
    for k,v in record["sources"].items():
        assert sha(HERE/k)==v,k


def ledger(k):
    item = read(FILES/(k+"-cluster.json"))
    for name,value in item["hashes"].items():
        assert sha(FILES/name)==value,name
    assert set(item["hashes"])==set(item["raw"].values())
    assert set(item["jobs"])=={p.split("/")[0] for p in item["raw"]}
    return item


def run_cost(names):
    jobs,events = {},[]
    for name in names:
        for i,j in ledger(name)["jobs"].items():
            assert i not in jobs and j["state"]=="COMPLETED" and j["code"]=="0:0"
            assert "gres/gpu=1" in j["allocation"] and j["cap_minutes"]<=600
            jobs[i] = j
            events.extend([(datetime.fromisoformat(j["start_utc"]),1),
                           (datetime.fromisoformat(j["end_utc"]),-1)])
    active = peak = 0
    for _,q in sorted(events):
        active += q
        peak = max(active,peak)
    assert active==0 and peak<=5
    return dict(n=len(jobs),peak=peak,cap=max(t["cap_minutes"] for t in jobs.values()),
                longest=max(t["allocated_seconds"] for t in jobs.values()),
                seconds=sum(t["allocated_seconds"] for t in jobs.values()))


def check_tables():
    fresh = ledger("fresh")
    histories = steps = 0
    for i,name in enumerate(fresh["raw"].values()):
        table = read(FILES/name)
        assert i==table["shard"] and i*12288==table["first"] and table["n"]==12288
        assert table["source"]==read(HERE/"cohort.json")["sha"]
        assert table["checkpoint"]=="20e9dc7ebf83b9b41a8b3f58f5fd94ee3a7eb0b0d245bdeeb14e2f1488d1daaf"
        verify(table)
        histories += table["histories"]
        steps += table["paid"]
    return dict(n=histories,steps=steps)


def fits(name):
    parts = []
    for i,file in enumerate(ledger(name)["raw"].values()):
        part = read(FILES/file)
        verify(part)
        assert part["seed"]==SEEDS[i] and part["ledger"]==sha(PREV/"evidence/bank-cluster.json")
        assert part["sources"]==(parts[0]["sources"] if i else part["sources"])
        arms = {"joint",*ARMS}
        if name=="shared":
            arms.update(("local_parent","misaligned"))
            assert part["prior"]["n"]==7279
            assert not parts or part["prior"]==parts[0]["prior"]
        assert set(part["models"])==arms
        for arm,m in part["models"].items():
            assert m["n"]==18267 and m["cal"]==620 and m["steps"]==2304
            assert len(m["curve"])==24 and min(m["grad"].values())>0 and min(m["cast_change"].values())>0
            assert m["symmetry"]["swap_equal"] and max(v for k,v in m["symmetry"].items() if k!="swap_equal")<.001
            assert m["selected"]==1+int(np.argmin([row["error"] for row in m["curve"]]))
            assert m["params"]==(58755 if name=="shared" else 137487)
        parts.append(part)
    assert len(parts)==3
    return parts


def measurements(kind,fit):
    t = ledger(kind)
    assert len(t["raw"])==1
    r = read(FILES/next(iter(t["raw"].values())))
    verify(r)
    assert r["evaluator"]==sha(HERE/"evaluate.py") and r["affinity_code"]==sha(HERE/"affinity.py")
    assert r["shared_maps"]==(fit=="shared")
    for group,name in [(fit,"models"),("fresh","banks")]:
        manifest = ledger(group)
        assert r[name]=={k.split("/")[0]:manifest["hashes"][v] for k,v in manifest["raw"].items()}
    assert len(r["equivariance"])==3 and all(a["swap_equal"] for a in r["equivariance"])
    assert len(r["index"])==check_tables()["n"]
    return r


def training_stats(parts):
    data = {}
    for k in sorted(parts[0]["models"]):
        runs = [r["models"][k] for r in parts]
        data[k] = dict(selected=[r["selected"] for r in runs],params=runs[0]["params"],
            before=[r["initial"]["error"] for r in runs],
            best=[r["curve"][r["selected"]-1]["error"] for r in runs],
            error=np.mean([[c["error"] for c in r["curve"]] for r in runs],axis=0).tolist(),
            training=np.mean([[c["loss"] for c in r["curve"]] for r in runs],axis=0).tolist(),
            seconds=sum(r["seconds"] for r in runs))
        if "gain" in runs[0]["curve"][0]:
            data[k]["calibration_pp"] = np.mean([[c["gain"] for c in r["curve"]] for r in runs],axis=0).tolist()
    return data


class Pools:
    """Resample all 768 pools, including those with no qualifying pair."""
    def __init__(self,index,draws=10000):
        self.pools = index//64
        self.draws = np.random.default_rng(15120).multinomial(768,np.full(768,1/768),draws).astype(float)

    def totals(self,v):
        counts = np.bincount(self.pools,weights=v,minlength=768)
        return np.einsum("ij,j->i",self.draws,counts)

    def compare(self,diff,mask):
        # Difference by seed, history, pair. Equal pair weights on the named subset.
        assert diff.ndim==3 and diff.shape[1:]==mask.shape
        rows = (diff*mask[None]).sum(2)
        n = mask.sum(1)
        if not n.sum():
            return None
        sums,den = self.totals(rows.mean(0)),self.totals(n)
        point = 100*rows.sum(1)/n.sum()
        keep = den>0
        return dict(n=int(n.sum()),histories=int((n>0).sum()),pp=float(point.mean()),seed=point.tolist(),
              wins=(rows>1.e-9).sum(1).tolist(),losses=(rows< -1.e-9).sum(1).tolist(),
              ci=np.quantile(100*sums[keep]/den[keep],[.025,.975]).tolist())


def policy_data(r):
    ids = np.asarray(r["index"],int)
    n = len(ids)
    assert np.all(np.diff(ids)>0) and min(ids)>=0 and max(ids)<49152
    y = np.asarray(r["outcome"],float)
    assert y.shape==(n,16,3) and np.isin(y,[0.,1.]).all()
    horizon = (y[:,4::2]-y[:,5::2])*.5
    gap = horizon.mean(2)
    coin = (y[:,4::2]+y[:,5::2]).mean(2)*.5
    target = np.asarray(r["target"])
    shared = np.asarray(r["shared"],bool)
    free = ~np.asarray(r["prior"],bool)
    all_pairs = np.ones_like(gap,bool)
    assert shared.shape==target.shape==gap.shape and np.isin(target,[-1,0,1]).all()
    masks = dict(main=free[:,None]&all_pairs,all=all_pairs,shared=free[:,None]&shared,
                 disjoint=free[:,None]&~shared,covered=free[:,None]&(target!=0),
                 missing=free[:,None]&(target==0))
    direction = {"coin":np.zeros((1,n,6))}
    for key,rows in r["moves"].items():
        a = np.array([s["direction"] for s in rows])
        assert a.shape==(1 if key in (*DIRECT[1:7],"frequency") else 3,n,6),key
        assert np.isin(a,[-1,0,1]).all()
        direction[key] = a
    return ids,y,gap,horizon,coin,target,masks,direction


def examples(ids,names,mask,directions,gap,rival):
    joint = directions["joint"]
    d = (joint-directions[rival])*gap
    out = {}
    for sign,label in [(1,"joint_win"),(-1,"joint_loss")]:
        keep = (sign*d>1.e-9).all(0)&mask
        hist,pair = np.nonzero(keep)
        v = dict(n=len(hist))
        if len(hist):
            i,j = int(hist[0]),int(pair[0])
            v.update(index=int(ids[i]),id=names[ids[i]][:16],pair=j,
                     joint=joint[:,i,j].tolist(),rival=directions[rival][:,i,j].tolist())
        out[label] = v
    return out


def evaluate(r,names,boot):
    ids,y,gap,horizon,coin,t,masks,moves = policy_data(r)
    main = masks["main"]
    free = main[:,0]
    joint = moves["joint"]
    results = {}
    for k,a in moves.items():
        gain = a*gap
        z = (joint-a)*gap
        row = dict(over_coin=boot.compare(gain,main),joint_minus=boot.compare(z,main),
            unrestricted=boot.compare(gain,masks["all"]),score=float(100*(gain+coin)[:,main].mean()),
            accuracy=float(50+50*(a*t)[:,masks["covered"]].mean()),
            ties=int((a[:,main]==0).sum()),agree_joint=float((a==joint)[:,main].mean()),
            by_horizon=(100*(a[:,:,:,None]*horizon)[:,main].mean((0,1))).tolist())
        if k in ("joint","parent","local","add","swap","trial_sign","equality","misaligned",
                 "frequency","marginal","local_parent","joint_local","joint_swap"):
            row["subgroups"] = {s:dict(gain=boot.compare(gain,masks[s]),difference=boot.compare(z,masks[s]))
                                for s in ("shared","disjoint","covered","missing")}
        if k!="coin" and "classification" in r["moves"][k][0]:
            clas = np.array([q["classification"] for q in r["moves"][k]])
            actual = np.where(t==1,0,np.where(t==-1,1,2))
            row["three_class"] = float(100*(clas==actual)[:,main].mean())
            choose = np.array([q["pair"] for q in r["moves"][k]])
            assert (choose>=0).all() and (choose<6).all()
            picked = np.take_along_axis(gain+coin,choose[:,:,None],axis=2)
            row["chosen"] = float(100*picked[:,free].mean())
            row["minus_repeat"] = boot.compare(picked-y[:,0].mean(1)[None,:,None],free[:,None])
        results[k] = row
    opponents = [*ARMS,*DIRECT]
    trained = list(ARMS)
    if r["shared_maps"]:
        opponents += ["frequency","local_parent","misaligned"]
        trained += ["local_parent","misaligned"]
    tests = dict(positive=all(results[k]["joint_minus"]["ci"][0]>0 for k in opponents),
                 seeds=all(min(results[k]["joint_minus"]["seed"])>0 for k in trained),
                 disjoint=results["parent"]["subgroups"]["disjoint"]["difference"]["ci"][0]>0)
    tests["joint"] = tests["positive"] and tests["seeds"]
    unrestricted = np.abs(gap).sum(1)
    best = np.einsum("ni,ki->nk",gap,COHERENT).max(1)
    assert np.isfinite(best).all() and (best<=unrestricted+1.e-9).all()
    opportunities = dict(oracle_pp=float(100*unrestricted[free].mean()/6),
              coherent_pp=float(100*best[free].mean()/6),violations=int(((unrestricted-best>1.e-8)&free).sum()),
              truth_pp=float(100*(t*gap)[main].mean()),repeat=float(100*y[free,0].mean()),
              neither=float(100*(t[main]==0).mean()),
              majority=float(max(100*(t[main]==value).mean() for value in (-1,0,1))),
              coin=float(100*coin[main].mean()),coin_horizon=(100*((y[:,4::2]+y[:,5::2])*.5)[main].mean(0)).tolist())
    by_mask = {k:dict(pairs=int(m.sum()),histories=int(m.any(1).sum()),different=int((gap[m]!=0).sum()),
                     covered=int((t[m]!=0).sum())) for k,m in masks.items()}
    witnesses = {k:examples(ids,names,main,moves,gap,k) for k in ("parent","add","local","swap")}
    for d in witnesses.values():
        for v in d.values():
            if v["n"]:
                i,j = np.searchsorted(ids,v["index"]),v["pair"]
                v.update(outcome=y[i,4+2*j:6+2*j].astype(int).tolist(),
                         target=int(t[i,j]),overlap=bool(masks["shared"][i,j]))
    return dict(arms=results,opportunity=opportunities,tests=tests,groups=by_mask,examples=witnesses,
                equivariance=r["equivariance"],ms={k:float(1000*np.median(t)) for k,t in r["read_seconds"].items()})


def main():
    names = membership()
    base,extra = fits("fit"),fits("shared")
    a,b = measurements("pred","fit"),measurements("tied","shared")
    for k in ("banks","index","prior","shared","target","outcome","covered"):
        assert a[k]==b[k],k
    for k in DIRECT[1:7]:
        assert a["moves"][k]==b["moves"][k]
    ids,y,gap,_,_,_,masks,original = policy_data(a)
    current = policy_data(b)[-1]
    boot = Pools(ids)
    one,two = evaluate(a,names,boot),evaluate(b,names,boot)
    contrasts = {k:boot.compare((current[k]-original[k])*gap,masks["main"])
                 for k in ("joint","parent","add","local","marginal","swap")}
    interaction = (current["joint"]-current["parent"])-(current["local"]-current["local_parent"])
    contrasts["interaction"] = boot.compare(interaction*gap,masks["main"])
    structure = [contrasts["joint"],two["arms"]["misaligned"]["joint_minus"]]
    two["tests"]["structure"] = all(d["ci"][0]>0 and min(d["seed"])>0 for d in structure)
    two["tests"]["interaction"] = contrasts["interaction"]["ci"][0]>0
    two["tests"]["full"] = two["tests"]["structure"] and two["tests"]["joint"]
    relation = read(FILES/"relations.json")
    assert relation["indices"]==extra[0]["prior"]["indices"]
    for raw,filename in read(PREV/"evidence/bank-cluster.json")["raw"].items():
        assert relation["hashes"][raw.split("/")[0]]==read(PREV/"evidence"/filename)["parts"]["train"]["sha"]
    cost = run_cost(("fresh","fit","pred","shared","tied"))
    cost["peak_bytes"] = max(v["peak_cuda"] for v in [*base,*extra,a,b,*[read(FILES/f"fresh-{i}.json") for i in range(4)]])
    out = dict(original=one,shared=two,contrasts=contrasts,train=training_stats(base),
               extension=training_stats(extra),cost=cost,table=check_tables(),relations=relation['counts'])
    (FILES/"report.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("job totals",cost)
    for k in ("original","shared"):
        print(k,out[k]["tests"])
        print({name:round(d["over_coin"]["pp"],3) for name,d in out[k]["arms"].items()})


if __name__=="__main__":
    main()
