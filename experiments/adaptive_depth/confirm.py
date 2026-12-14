"""Audit fixed-width and compact higher-budget outcomes without loading the model."""
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
FILES = HERE/"evidence"
N = 4096
POOLS = 64
BOOT = np.random.default_rng(1416).multinomial(POOLS,np.full(POOLS,1/POOLS),10000)
ARMS = ("serial","every","early","cycle","sites","other","sham")
COUNT = np.array([bin(i).count("1") for i in range(1<<15)])


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read():
    run = json.loads((FILES/"replication-jobs.json").read_text())
    for name,value in run["hashes"].items():
        assert value==digest(FILES/name)
    m = json.loads((HERE/"replication.json").read_text())
    assert m["generator"]==digest(HERE/"replicate_data.py")
    assert m["adaptive"]==digest(HERE/"cohort.json")
    assert len(set(m["ids"]))==N and not set(m["ids"])&set(json.loads((HERE/"cohort.json").read_text())["ids"])
    original = json.loads((FILES/"bank.json").read_text())
    out = []
    for i in range(4):
        r = json.loads(gzip.decompress((FILES/f"confirm-{i}.json.gz").read_bytes()))
        assert i==r["shard"] and r["ids"]==m["ids"][1024*i:1024*(i+1)]
        assert r["device"]==original["device"] and r["torch"]==original["torch"]
        assert r["checkpoint"]==original["weights"] and r["config"]==original["config"]
        for k,v in r["sources"].items():
            assert v==digest(HERE/k),k
        assert r["fresh"]==m["held_sha"]
        out.append(r)
    return out


def contrast(a,b):
    assert a.shape==b.shape==(N,)
    x = a.astype(int)-b.astype(int)
    by_pool = x.reshape(POOLS,-1).sum(1)
    draws = BOOT@by_pool
    return dict(gain=int((x>0).sum()),loss=int((x<0).sum()),pp=100*x.mean(),
            ci=(100*np.quantile(draws,[.025,.975])/N).tolist(),
            groups=[int(t.sum()) for t in (by_pool>0,by_pool==0,by_pool<0)])


def check(scores,arm,track,stopped,fixed):
    c,w,d,history,k = scores.T
    assert scores.shape==(N,5) and ((c>=0)&(c<=81)).all()
    assert ((w<=126)&(d>=6)&(d<=w)).all()
    assert (w.reshape(-1,64).sum(1)<=1024).all()
    assert (w[stopped]==6).all() and (c[stopped]==track[stopped,0]).all()
    assert np.array_equal(w,d+4*COUNT[history])
    assert (history>=0).all() and np.array_equal(history,(1<<COUNT[history])-1)
    if arm in ("serial","every"):
        assert not history.any()
    if arm=="early":
        assert (history<=1).all()
    if arm not in ("serial","every","early"):
        assert np.array_equal(COUNT[history],(w-6+4)//8)
    assert ((k>=0)&(k<211)).all()
    t = k>=121
    assert ((history[t]>>((k[t]-121)//6))&1).all()
    assert (k[~t]<=d[~t]-6).all()
    if fixed:
        assert np.array_equal(c[~t],track[np.arange(N)[~t],k[~t]])
        if arm=="sham":
            assert np.array_equal(c[t],track[np.arange(N)[t],2+4*((k[t]-121)//6)])


def times(ms):
    assert ms.shape==(POOLS,) and (ms>0).all() and np.isfinite(ms).all()
    return dict(mean_ms=ms.mean(),median_ms=float(np.median(ms)),p95_ms=float(np.quantile(ms,.95)),
                per_second=64000/ms.mean())


def analyze(parts):
    track = np.concatenate([r["track"] for r in parts])
    ids = sum([r["ids"] for r in parts],[])
    stopped = np.concatenate([r["exit"] for r in parts])
    native = np.concatenate([r["native"]["correct"] for r in parts])
    assert np.array_equal(track[:,10],native)
    yes = track==81
    first = np.where(yes.any(1),yes.argmax(1)+6,-1)
    report = dict(n=N,pools=POOLS,resamples=10000,bootstrap_seed=1416,
        initial=dict(solved=int(yes[:,0].sum()),exit=int(stopped.sum()),
                     errors=int((stopped&~yes[:,0]).sum())),
        track={d:int(yes[:,d-6].sum()) for d in (6,16,30,62,126)},
        reversals=int((yes[:,:-1]&~yes[:,1:]).sum()),
        native=dict(exact=int((native==81).sum()),percent=100*(native==81).mean(),
                     **times(np.concatenate([r["native"]["ms"] for r in parts]))),
        peak_cuda=max(r["peak_cuda"] for r in parts))
    tables = {}
    for mode in ("fixed","live"):
        stats = {}
        outcomes = {"native":native==81}
        tables[mode] = {}
        for arm in ARMS:
            a = np.concatenate([r[mode][arm] for r in parts])
            tables[mode][arm] = a
            check(a,arm,track,stopped,mode=="fixed")
            c,w,d,history,k = a.T
            outcome = c==81
            outcomes[arm] = outcome
            armstats = dict(exact=int(outcome.sum()),percent=100*outcome.mean(),mean=w.mean(),
                peak=int(w.max()),depth=d.mean(),max_depth=int(d.max()),past30=int((d>30).sum()),
                past62=int((d>62).sum()),at_cap=int((w==126).sum()),unused=int(N*16-w.sum()),
                pairs=int(COUNT[history].sum()),saved_trial=int((k>=121).sum()),
                solved_with_trial=int(((k>=121)&outcome).sum()),
                lost_initial=int((yes[:,0]&~outcome).sum()))
            if mode=="fixed":
                armstats.update(off_track=int(((first<0)&outcome).sum()),
                    missed_on_track=int(((first>=0)&~outcome).sum()))
            else:
                calls = np.concatenate([r["calls"][arm] for r in parts])
                armstats.update(times(np.concatenate([r["ms"][arm] for r in parts])))
                armstats.update(dispatch=calls.mean(),max_dispatch=int(calls.max()),
                    changed_exact=int((outcome!=(tables["fixed"][arm][:,0]==81)).sum()))
            stats[arm] = armstats
        report[mode] = dict(metrics=stats,comparisons={a:{b:contrast(outcomes[a],v)
                     for b,v in outcomes.items() if b!=a} for a in ARMS})
    def pass_control(arm):
        return bool(report["fixed"]["comparisons"]["cycle"][arm]["ci"][0]>0
                and report["live"]["comparisons"]["cycle"][arm]["pp"]>0)
    primary = all(pass_control(a) for a in ("every","serial","early"))
    sham = all(report[m]["comparisons"]["cycle"]["sham"]["ci"][0]>0 for m in ("fixed","live"))
    report["decision"] = dict(repeated=primary,survives_sham=sham,
            same_site=primary and sham and pass_control("sites") and pass_control("other"))
    # Descriptive only. Allocation and precision can change the contributors.
    report["diagnostics"] = {}
    gained,lost = {},{}
    for mode,t in tables.items():
        w = t["cycle"][:,0]==81
        b = t["every"][:,0]==81
        gain,loss = w&~b,~w&b
        gained[mode],lost[mode] = gain,loss
        k = t["cycle"][:,4]
        report["diagnostics"][mode] = dict(
            gain_main=int((gain&(k<=120)).sum()),
            gain_first=int((gain&(k>=121)&(k<127)).sum()),
            gain_later=int((gain&(k>=127)).sum()),
            gain_other_also=int((gain&(t["other"][:,0]==81)).sum()),
            gain_sham_also=int((gain&(t["sham"][:,0]==81)).sum()))
    report["diagnostics"]["overlap"] = dict(
        gain=int((gained["fixed"]&gained["live"]).sum()),
        loss=int((lost["fixed"]&lost["live"]).sum()))
    unique = gained["fixed"]&gained["live"]
    for table in tables.values():
        for arm in ("sites","other"):
            unique &= table[arm][:,0]!=81
    report["diagnostics"]["overlap"]["beats_sites_and_other"] = int(unique.sum())
    report["diagnostics"]["depth_shortfall_fixed"] = int((lost["fixed"]&
        (tables["fixed"]["cycle"][:,2]<first)).sum())
    dt = np.concatenate([r["ms"]["cycle"] for r in parts])-np.concatenate([r["ms"]["every"] for r in parts])
    report["diagnostics"]["cost"] = dict(pools_faster=int((dt<0).sum()),median_delta_ms=float(np.median(dt)))
    report["instances"] = {}
    for kind in ("off_track","loses_depth","late_pair","fixed_loss"):
        mask = np.ones(N,bool)
        for t in tables.values():
            win = t["cycle"][:,0]==81
            if kind=="fixed_loss":
                keep = lost["fixed"]
            elif kind=="off_track":
                keep = win & (first<0) & (t["every"][:,0]<81)
            elif kind=="late_pair":
                keep = win & (t["cycle"][:,4]>=127)&(t["early"][:,0]<81)&(t["every"][:,0]<81)
            else:
                keep = ~win & (t["every"][:,0]==81)&(t["cycle"][:,2]<first)
            mask &= keep
        available = np.flatnonzero(mask)
        ex = dict(available=len(available))
        if len(available):
            i = int(available[0])
            ex.update(index=i,id=ids[i][:16],first=int(first[i]),at_six=int(track[i,0]),
                outcomes={mode:{k:a[i].tolist() for k,a in t.items()} for mode,t in tables.items()})
        report["instances"][kind] = ex
    return report


def main():
    report = analyze(read())
    (FILES/"replication-report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for mode in ("fixed","live"):
        print(mode,{a:v["exact"] for a,v in report[mode]["metrics"].items()})
    print(report["decision"])


if __name__=="__main__":
    main()
