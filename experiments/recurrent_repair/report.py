"""Reconstruct scores, decisions, intervals and resource use from the public ledgers."""
from datetime import datetime
import json
from pathlib import Path
import numpy as np

from experiments.symbol_pairing.report import read, sha

HERE = Path(__file__).parent
FILES = HERE/"evidence"
SEEDS = (17,47,83)
ARMS = ("exchange","independent","static","parent","pooled")
ALL = (*ARMS,"frozen","first","second")
COUNT = 49152
W = 48
B = 1024
TRM = 42*3*97*512*(512+1536)+97*512*11+512*2
REPAIR = 81*9*(2*(16*32+32*32+8*(32*32+81*32+160*64+64*64+32))+3*(64*32+32))


def ledger(key):
    meta = read(FILES/(key+"-cluster.json"))
    assert meta["base_revision"]=="70ce1c66e8b2ecfe0323359c170538ad30506f25"
    assert list(meta["jobs"])==[j.split("/")[0] for j in meta["raw"]]
    records = []
    for i,name in enumerate(meta["raw"].values()):
        assert sha(FILES/name)==meta["hashes"][name]
        data = read(FILES/name)
        assert data["device"]=="NVIDIA GH200 120GB"
        for k,v in data["sources"].items():
            assert v==sha(HERE/k),k
        if key=="train":
            assert data["seed"]==SEEDS[i]
        else:
            assert data["mode"]==i
            assert data["checkpoint"]=="20e9dc7ebf83b9b41a8b3f58f5fd94ee3a7eb0b0d245bdeeb14e2f1488d1daaf"
        records.append(data)
    assert len(records)==dict(train=3,pilot=1,policy=1).get(key,4)
    return meta["jobs"],records


def fits(bank,train):
    counts = {}
    for part,size in (("train",196608),("cal",16384)):
        waves = [w for r in bank for w in r["parts"][part]["waves"]]
        assert [w["wave"] for w in waves]==list(range(size//B))
        counts[part] = sum(w["rows"] for w in waves)
        assert all(w["active"]<=16384 and w["active"]<=64*w["calls"] for w in waves)
    models = {k:[] for k in ARMS}
    for data in train:
        assert data["maps"]==train[0]["maps"] and data["indices"]==train[0]["indices"]
        assert data["cal"]==train[0]["cal"]
        assert set(data["models"])==set(ARMS)
        orders = {}
        for arm,q in data["models"].items():
            trace = q["curve"]
            assert q["n"]==counts["train"] and q["cal"]==counts["cal"]
            assert min(q["grad"].values())>0 and min(q["cast_change"].values())>0
            assert q["check"]["lane_swap_exact"] and q["check"]["bf16_route"]>0
            assert (q["check"]["private_response"]==0)==(arm=="independent")
            assert q["check"]["relabel"]<.01
            assert q["steps"]==len(trace)*((q["n"]+127)//128)
            ce = np.array([v["ce"] for v in trace])
            assert len(trace)==(24 if ce[12:16].sum()<=.99*ce[8:12].sum() else 16)
            assert q["selected"]==int(ce.argmin()+1)
            for i,v in enumerate(trace):
                assert orders.setdefault(i,v["order"])==v["order"]
            row = trace[q["selected"]-1]
            models[arm].append(dict(selected=q["selected"],epochs=len(trace),steps=q["steps"],
                           params=q["params"],ce=row["ce"],cal=row["solves"],rescue=row["rescue"]))
    assert len({q["params"] for arr in models.values() for q in arr})==1
    return dict(counts=counts,cal=train[0]["cal"],models=models)


def resources(sections):
    jobs,tc,events = {},{},[]
    for name,group in sections.items():
        tc[name] = sum(v["allocated_seconds"] for v in group.values())
        for j,q in group.items():
            assert j not in jobs and q["state"]=="COMPLETED" and q["code"]=="0:0"
            assert q["cap_minutes"]<=600 and "gres/gpu=1" in q["allocation"]
            jobs[j] = q
            a,b = map(datetime.fromisoformat,(q["start_utc"],q["end_utc"]))
            assert abs((b-a).total_seconds()-q["allocated_seconds"])<=1
            events.extend([(a,1),(b,-1)])
    peak = int(np.cumsum([v for _,v in sorted(events)]).max())
    assert peak<=5
    return dict(seconds=tc,total=sum(tc.values()),peak=peak,
                longest=max(q["allocated_seconds"] for q in jobs.values()))


def validate(r):
    ids = np.asarray(r["ids"])
    work = np.asarray(r["work"])
    n = len(ids)
    assert work.shape==(B,) and work.min()>=6 and work.max()<=126
    assert (work.reshape(-1,64).sum(1)<=1024).all() and ((work-6)%4==0).all()
    assert np.array_equal(ids,np.flatnonzero(work>=18))
    assert r["parity"] and len(r["order"])==4
    assert set(r["order"])=={"exchange","parent","ordinary","next"}
    assert r["timing"]["current"]["calls"]*64>=work.sum()
    assert all(v["seconds"]>0 for v in r["timing"].values())
    assert set(r["models"])=={f"{arm}-{s}" for arm in ALL for s in SEEDS}
    for v in r["models"].values():
        assert np.shape(v)==(5,n) and np.isin(v,[0,1]).all()
    for k in ("hard","missing","prior","post","mean"):
        assert len(r[k])==n and np.isin(r[k],[0,1]).all()
    assert not (np.array(r["prior"])&r["hard"]).any()
    assert np.less_equal(r["missing"],r["hard"]).all()
    keep = np.asarray(r["confidence"],np.float32)<np.float32(.98)
    use = ids[keep]
    for k,v in r["live"].items():
        assert len(v)==B and np.isin(v,[0,1]).all()
        same = np.asarray(r["live"]["current"])
        changed = np.flatnonzero(same!=v)
        assert np.isin(changed,use).all()
        if k in ("exchange","parent"):
            assert r["timing"][k]["calls"]==(len(use)+63)//64
            assert np.array_equal(np.asarray(v)[use],np.asarray(r["models"][k+"-17"][2])[keep])
        if k in ("ordinary","next"):
            assert r["timing"][k]["calls"]*64>=4*len(use)
    assert r["timing"]["ordinary"]["calls"]==4*((len(use)+63)//64)
    n_pair = int(((work[use]-14)%8==0).sum())
    assert r["timing"]["next"]["calls"]==2*((2*n_pair+63)//64)+4*((len(use)-n_pair+63)//64)
    for k,item in r["projection"].items():
        solved = int(np.array(r["live"][k])[use].sum())
        assert solved<=item["restored"]<=solved+item["changed"]
        if k in ("parent","exchange"):
            assert item["changed"]==item["invalid"]==0
    return keep


def estimate(changes,mask,draws):
    assert changes.shape==(len(SEEDS),COUNT) and mask.dtype==bool and mask.shape==(COUNT,)
    d = changes*mask[None]
    count = mask.reshape(W,B).sum(1)
    sums = d.reshape(len(SEEDS),W,B).sum(2).mean(0)
    bootstrap = 100*sums[draws].sum(1)/count[draws].sum(1)
    ci = np.percentile(bootstrap,[2.5,97.5]).tolist()
    net = d.sum(1)
    return dict(wins=(d>0).sum(1).tolist(),losses=(d<0).sum(1).tolist(),net=net.tolist(),
                pp=100*float(net.mean())/int(mask.sum()),ci=ci,positive=bool(ci[0]>0 and (net>0).all()))

def paired_arrays(rows):
    funded = np.zeros(COUNT,bool)
    masks = {name:np.zeros(COUNT,bool) for name in ("hard","missing","survivors")}
    controls = {k:np.zeros(COUNT,np.int8) for k in ("prior","post","mean")}
    live = {k:np.array([r["live"][k] for r in rows],np.int8).reshape(COUNT)
            for k in ("current","ordinary","next")}
    results = {k:np.zeros((3,5,COUNT),np.int8) for k in ALL}
    for j,r in enumerate(rows):
        assert r["index"]==j
        keep = validate(r)
        idx = np.array(r["ids"])+B*j
        funded[idx] = True
        masks["survivors"][idx] = keep
        for k in ("hard","missing"):
            masks[k][idx] = r[k]
        for k in controls:
            controls[k][idx] = r[k]
        for k,v in results.items():
            v[:,:,idx] = [r["models"][k+"-"+str(s)] for s in SEEDS]
    masks["funded"] = funded
    direct = {**controls,**live}
    for k,v in results.items():
        direct[k] = v[:,2]
        live[k] = np.where(masks["survivors"][None],v[:,2],live["current"][None])
    return masks,direct,live,results


def comparisons(scores,mask,draws):
    result = {}
    for k,v in scores.items():
        numbers = np.atleast_2d(v)[:,mask].sum(1)
        result[k] = dict(count=numbers.tolist(),pct=100*float(numbers.mean())/int(mask.sum()))
    pairs = {}
    for a in ("exchange","parent"):
        pairs[a] = {k:estimate(scores[a]-v,mask,draws) for k,v in scores.items() if k!=a}
    return dict(n=int(mask.sum()),answers=result,contrasts=pairs)


def rates(rows,draws):
    out = {}
    base = np.array([r["timing"]["current"]["seconds"] for r in rows])
    active = sum(sum(r["work"]) for r in rows)
    paid = sum(r["timing"]["current"]["calls"]*64 for r in rows)
    survivors = sum(np.count_nonzero(np.array(r["confidence"],np.float32)<np.float32(.98)) for r in rows)
    for k in ("current","ordinary","next","exchange","parent"):
        delta = np.zeros_like(base)
        extra = 0
        if k!="current":
            delta = np.array([r["timing"][k]["seconds"] for r in rows])
            extra = sum(r["timing"][k]["calls"]*64 for r in rows)
        learn = k in ARMS
        aux = survivors if learn else 0
        added = 4*survivors if k in ("ordinary","next") else 0
        total = base+delta
        out[k] = dict(active=active+added,padded=paid+(0 if learn else extra),
                      repair=aux,repair_padded=extra if learn else 0,
                      active_macs=(active+added)*TRM+aux*REPAIR,
                      paid_macs=paid*TRM+extra*(REPAIR if learn else TRM),
                      seconds=float(total.sum()),ms_per_wave=float(1000*total.mean()),
                      delta_ms_per_wave=float(1000*delta.mean()),
                      delta_ci=np.percentile(1000*delta[draws].mean(1),[2.5,97.5]).tolist(),
                      median_ms=float(1000*np.median(total)),per_second=COUNT/float(total.sum()))
    return dict(matrix_macs=dict(step=TRM,corrector=REPAIR),timing=out)


def aggregate(rows):
    assert len(rows)==W
    masks,standalone,live,results = paired_arrays(rows)
    draws = np.random.default_rng(18121).integers(0,W,(10000,W))
    answer = {k:comparisons(standalone,m,draws) for k,m in masks.items()}
    for k,m in masks.items():
        answer[k]["progress"] = {name:z[:,:,m].sum(-1).tolist() for name,z in results.items()}
    answer["application"] = comparisons(live,np.ones(COUNT,bool),draws)
    deltas = answer["hard"]["contrasts"]["exchange"]
    useful = {}
    for k in ("exchange","parent"):
        paths = answer["application"]["contrasts"][k]
        useful[k] = all(paths[r]["positive"] for r in ("current","ordinary","next"))
    answer["gates"] = dict(primary=deltas["independent"]["positive"],
                           exchange=all(deltas[k]["positive"] for k in
                                        ("independent","parent","pooled","static","frozen")),
                           backup=useful)
    answer["projection"] = {k:{name:sum(r["projection"][k][name] for r in rows)
                              for name in ("changed","invalid","restored")} for k in rows[0]["projection"]}
    return dict(**answer,**rates(rows,draws))


def main():
    sections = {}
    sections["bank"],bank = ledger("bank")
    sections["train"],train = ledger("train")
    sections["pilot"],pilot = ledger("pilot")
    assert pilot[0]["model"]==train[0]["models"]["pooled"]["sha"]
    sections["evaluate"],data = ledger("evaluate")
    rows = [r for q in data for r in q["waves"]]
    report = aggregate(rows)
    report["training"] = fits(bank,train)
    report["resources"] = resources(sections)
    report["examples"] = {}
    for d in data:
        for k,v in d["examples"].items():
            report["examples"].setdefault(k,v)
    (FILES/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for group in ("hard","missing","survivors","application"):
        r = report[group]
        print(group,r["n"],{k:v["count"] for k,v in r["answers"].items()})
    print(report["gates"],report["resources"])


if __name__=="__main__":
    main()
