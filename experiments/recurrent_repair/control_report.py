"""Rebuild the history test from hashed outcomes. No model execution."""
import hashlib
import json
import numpy as np

from .report import FILES, HERE, SEEDS, B, TRM, REPAIR, read, sha, resources, ledger
from .replication_report import membership as previous
from .control import LEARNED, PRIOR, PLAIN
from .control_cal import select
from .control_run import calibration_hash

W = 32
N = W*B


def membership():
    meta = read(HERE/"controls.json")
    assert meta["generator"]==sha(HERE/"control_inputs.py")
    assert meta["replication"]==sha(HERE/"replica.json")
    assert meta["ids"]==sha(HERE/"controls.json.gz")
    ids = read(HERE/"controls.json.gz")["controls"]
    old = set(previous())
    old.update(set.union(*map(set,read(HERE/"ids.json.gz").values())))
    old.update(read(HERE.parent/"live_pairing/ids.json.gz"))
    old.update(read(HERE.parent/"symbol_pairing/ids.json.gz"))
    old.update(set.union(*map(set,read(HERE.parent/"released_digits/ids.json.gz").values())))
    assert len(old)==483328 and len(ids)==len(set(ids))==N and old.isdisjoint(ids)
    assert hashlib.sha256("".join(ids).encode()).hexdigest()==meta["order"]


def load(key,n):
    meta = read(FILES/(key+"-cluster.json"))
    assert meta["base_revision"]=="70ce1c66e8b2ecfe0323359c170538ad30506f25"
    assert list(meta["jobs"])==[j.split("/")[0] for j in meta["raw"]]
    records = []
    for i,name in enumerate(meta["raw"].values()):
        assert sha(FILES/name)==meta["hashes"][name]
        data = read(FILES/name)
        assert data["device"]=="NVIDIA GH200 120GB"
        for k,v in data["sources"].items():
            if key=="control_cal" and k=="control.py":
                assert v in (calibration_hash(),sha(HERE/k))
            else:
                assert v==sha(HERE/k),k
        assert data["mode"]==i
        if key!="snapshot":
            assert data["checkpoint"]=="20e9dc7ebf83b9b41a8b3f58f5fd94ee3a7eb0b0d245bdeeb14e2f1488d1daaf"
            assert data["config"]=="811e64a1fa2e923e601791339b736bb3bab8bd350778ba116908d7965c021777"
        records.append(data)
    assert len(records)==n
    return meta["jobs"],records


def fits(old,new):
    report = {}
    for orig,snap,seed in zip(old,new,SEEDS,strict=True):
        assert orig["seed"]==seed==snap["seed"]
        for k in ("maps","frequency","indices"):
            assert orig[k]==snap[k]
        for arm,m in snap["models"].items():
            assert arm in ("repeat","power")
            assert m["n"]==30999 and m["cal"]==2694 and m["params"]==19394
            assert min(m["grad"].values())>0 and min(m["cast_change"].values())>0
            assert m["check"]["lane_swap_exact"] and m["check"]["bf16_route"]>0
            assert m["check"]["private_response"]>0 and m["check"]["relabel"]<.01
            rows = m["curve"]
            ce = np.array([a["ce"] for a in rows])
            assert len(ce)==(24 if ce[12:16].sum()<=.99*ce[8:12].sum() else 16)
            assert m["selected"]==ce.argmin()+1
            base = orig["models"]["parent"]
            for a,b in zip(rows,base["curve"]):
                assert a["order"]==b["order"]
            report.setdefault(arm,[]).append(dict(epochs=len(ce),selected=m["selected"],
                                                  ce=float(ce.min()),steps=m["steps"]))
    return report


def selection(records):
    waves = [w for d in records for w in d["waves"]]
    for w in waves:
        assert set(w["answers"])==set(w["work"])==set((*PLAIN,*PRIOR))
        for k,row in w["answers"].items():
            assert len(row)==B and set(row)<={0,1} and w["work"][k]<=16384
    return select(waves)


def key(k,s):
    return f"{k}-{s}" if k in LEARNED else k


def check(r,fixed):
    tab = r["policies"]
    assert set(tab)=={key(k,s) for k in (*LEARNED,*fixed) for s in SEEDS}
    clocks = {key(k,17) for k in (*LEARNED,*fixed)}
    assert set(r["order"])==set(r["timing"])=={"all",*clocks} and r["parity"]
    for k,item in tab.items():
        w = np.asarray(item["work"])
        assert w.shape==(B,) and w.max()<=126 and w.min()>=6
        assert (w.reshape(-1,64).sum(1)<=1024).all()
        assert len(item["correct"])==B and set(item["correct"])<={0,1}
        single = k.startswith("single-")
        if single:
            assert np.all((w==6)|(w==8)|(w==12)|((w>=14)&((w-14)%4==0)))
        else:
            assert ((w-6)%4==0).all()
        reads,padded = 0,0
        for stage,gate in (("start",8 if single else 10),("trial",14 if single else 18)):
            q = item[stage]
            ids = np.flatnonzero(w>=gate)
            assert np.array_equal(q["ids"],ids)
            if stage=="start":
                assert tab["current"]["start"]["ids"]==q["ids"]
            n = len(ids)
            e = np.array(q["correct"])
            mistakes = np.array(q["errors"])
            assert e.shape==mistakes.shape==((1 if single else 2),n)
            assert np.isin(e,[0,1]).all() and (mistakes>=0).all() and (mistakes<=5).all()
            assert np.all(np.less_equal(q["post"],np.asarray(q["prior"],bool)|e.any(0)))
            if k not in fixed and (stage=="start" or not k.startswith("cache-")):
                reads += n
                padded += (n+63)//64
        if k in clocks:
            t = r["timing"][k]
            assert t["seconds"]>0 and 64*t["calls"]>=w.sum() and t["aux"]==padded
    for s in SEEDS:
        a,b,c = (tab[key(k,s)] for k in ("double","cache","single"))
        assert a["start"]==b["start"] and a["trial"]["ids"]==b["trial"]["ids"]
        for field in ("first_input","first"):
            assert a["start"][field]==c["start"][field]
        assert a["start"]["correct"][0]==c["start"]["correct"][0]
        assert a["start"]["errors"][0]==c["start"]["errors"][0]


def compare(delta,draws):
    assert delta.shape==(3,W,B)
    per = delta.sum(axis=2).mean(axis=0)
    net = delta.sum(axis=(1,2))
    bounds = np.percentile(100*per[draws].mean(axis=1)/B,[2.5,97.5])
    return dict(wins=(delta>0).sum(axis=(1,2)).tolist(),losses=(delta<0).sum(axis=(1,2)).tolist(),
                net=net.tolist(),pp=100*float(net.mean())/N,ci=bounds.tolist(),
                waves_ahead=int((per>0).sum()),positive=bool((net>0).all() and bounds[0]>0),
                negative=bool((net<0).all() and bounds[1]<0))


def timing(waves,names,draws):
    result = {}
    temporal = np.array([w["timing"]["double-17"]["seconds"] for w in waves])
    for arm in names:
        k = key(arm,17)
        times = [w["timing"][k] for w in waves]
        records = [w["policies"][k] for w in waves]
        seconds = np.array([t["seconds"] for t in times])
        active = sum(sum(a["work"]) for a in records)
        paid = 64*sum(t["calls"] for t in times)
        rows = sum(len(r[field]["ids"]) for field in ("start","trial") for r in records)
        calls = 0
        if arm in LEARNED:
            calls = rows if arm!="cache" else sum(len(r["start"]["ids"]) for r in records)
        padded = 64*sum(t["aux"] for t in times)
        # Matrix products for the frequency rival execute on all active recipients.
        freq = rows*81*81*9 if arm in PRIOR else 0
        diff = 1000*(seconds-temporal)
        result[k] = dict(seconds=float(seconds.sum()),ms_per_wave=1000*float(seconds.mean()),
                         delta_ms=float(diff.mean()),ci=np.percentile(diff[draws].mean(1),[2.5,97.5]).tolist(),
                         active=active,padded=paid,reads=calls,padded_reads=padded,
                         active_macs=active*TRM+calls*REPAIR+freq,
                         paid_macs=paid*TRM+padded*REPAIR+freq)
    return result


def detail(waves,k):
    items = [w["policies"][k] for w in waves]
    result = dict(exact=sum(sum(q["correct"]) for q in items),
                  work=sum(sum(q["work"]) for q in items))
    for stage in ("start","trial"):
        parts = [q[stage] for q in items]
        trial = np.concatenate([a["correct"] for a in parts],1)
        errors = np.concatenate([a["errors"] for a in parts],1)
        before,after = (np.concatenate([q[c] for q in parts]) for c in ("prior","post"))
        new = after>before
        result[stage] = dict(n=len(before),a=int(trial[0].sum()),b_only=(
                          int((trial[1]>trial[0]).sum()) if len(trial)>1 else None),
                          prior=int(before.sum()),post=int(after.sum()),new=int(new.sum()),
                          lost=int((before>after).sum()),new_with_errors=int((new&(errors>0).all(0)).sum()),
                          given_errors=errors.sum(axis=1).tolist())
    return result


def aggregate(records,choices):
    fixed = ("current",*choices)
    names = (*fixed,*LEARNED)
    waves = [w for d in records for w in d["waves"]]
    assert [w["wave"] for w in waves]==list(range(W))
    for w in waves:
        check(w,fixed)
    draws = np.random.default_rng(18161).integers(0,W,(10000,W))
    solved = {k:np.array([[w["policies"][key(k,s)]["correct"] for w in waves]
                        for s in SEEDS],dtype=np.int16) for k in names}
    comparisons = {"double/"+k:compare(solved["double"]-solved[k],draws) for k in names if k!="double"}
    def wins(k):
        return comparisons["double/"+k]["positive"]
    gates = dict(history=wins("repeat") and wins("power"),recheck=wins("current"),
                 learned_over_rules=all(wins(k) for k in choices),
                 second_read=wins("cache"),second_copy=wins("single"))
    return dict(exact={k:v.sum((1,2)).tolist() for k,v in solved.items()},
                details={k:detail(waves,k) for k in waves[0]["policies"]},
                comparisons=comparisons,gates=gates,timing=timing(waves,names,draws))


def rebuild():
    membership()
    groups = {k:ledger(k)[0] for k in ("bank","train","pilot","evaluate","proposal","replicate","policy")}
    groups["snapshot"],train = load("snapshot",3)
    groups["control_cal"],cal = load("control_cal",2)
    groups["control_run"],tests = load("control_run",4)
    learned = fits(ledger("train")[1],train)
    total,chosen = selection(cal)
    for f in tests:
        assert f["totals"]==total and f["choices"]==list(chosen)
    result = aggregate(tests,chosen)
    result.update(training=learned,calibration=total,chosen=list(chosen),resources=resources(groups))
    return result


if __name__=="__main__":
    result = rebuild()
    (FILES/"controls.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for k,a in result["exact"].items():
        print(k,a,round(100*np.mean(a)/N,4))
    for k,v in result["comparisons"].items():
        print(k,v["wins"],v["losses"],v["net"],round(v["pp"],4),np.round(v["ci"],4))
    print(result["gates"],result["resources"])
