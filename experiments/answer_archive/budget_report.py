"""Descriptive width-versus-depth comparisons at fixed descent counts."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from ..prefix_memory.metrics import paired
from .audit_records import read, sha, require, JOBS, training, load_choices
from .budget import indices, PRIMARY, WIDE
from .choices import SEEDS
from .report import stack


def stats(x):
    return dict(pct=float(100*x.mean()),by_fit=x.sum(1).tolist())


def pool(e,hit,winner,width,k,t):
    columns = np.asarray(indices(width,k,t))
    require(e.shape==hit.shape and hit.dtype==np.bool_ and np.isfinite(e).all()
            and e.shape[:2]==winner.shape and e.shape[2]==3*width and winner.dtype==np.uint8
            and np.isin(winner,columns).all(),"wrong budget or future read")
    energy = columns[e[...,columns].argmin(-1)]
    def select(index):
        return np.take_along_axis(hit,index[...,None],-1)[...,0]
    return dict(private=select(winner),energy=select(energy),available=hit[...,columns].any(-1))


def contrast(a,b):
    # Positive means more depth helped, with a sign-count summary for the interaction.
    out = {k:paired(a[k],b[k]) for k in a}
    out["learned_minus_energy"] = paired(a["private"].astype(int)-b["private"],
                                           a["energy"].astype(int)-b["energy"])
    return out


def report():
    choices,panels,info = load_choices(training())
    folder = JOBS/info["job"]
    meta = read(folder/"score.json")
    require(sha(folder/"budgets.npz")==meta["budgets_sha"],"budget choices changed")
    with np.load(folder/"budgets.npz",allow_pickle=False) as pack:
        ids = dict(pack)
    out = {}
    for name,cases,width,batch in (("main",PRIMARY,8,16),("wide",WIDE,32,4)):
        def field(key):
            if width==8:
                return stack(panels,key)
            return np.stack([panels[s,"wide"][key][0,[0,1,3]].transpose(1,0,2).reshape(1024,96)
                             for s in SEEDS])
        scores = {key:field(key) for key in ("strict","shortest","exact")}
        energy = field("energy")
        observations,by_cost = {},{}
        for k,t in cases:
            tag = f"{k}_{t}"
            idx = np.stack([ids.pop(f"{name}_{s}_{tag}") for s in SEEDS])
            if width==8 and k==8 and t==168:
                require(np.array_equal(idx,choices["private"]),"full depth disagrees")
            nominees = len(indices(width,k,t))
            times = dict(private=[],energy=[])
            memory = []
            for s in SEEDS:
                tick = meta["runs"][str(s)]["standalone"][f"{batch}_{tag}"]
                require((tick["batch"],tick["steps"],tick["nominees"])==(batch,k*t,nominees),"timing")
                memory.append(tick["extra_peak"])
                for key in times:
                    seconds = np.asarray(tick["seconds"][key])
                    require(seconds.shape==(6,) and (seconds>0).all() and np.isfinite(seconds).all(),"time")
                    times[key].append(float(seconds.mean()*1000/batch))
            item = dict(width=k,depth=t,descents=k*t,nominees=nominees,batch=batch,
                        timing_ms=times,incremental_peak=memory)
            for key,hit in scores.items():
                a = pool(energy,hit,idx,width,k,t)
                item[key] = {m:stats(v) for m,v in a.items()}
                if key=="strict":
                    item["private_energy"] = paired(a["private"],a["energy"])
                    by_cost.setdefault(k*t,{})[tag] = a
            observations[tag] = item
        matched = {f"{a}-{b}":contrast(pools[a],pools[b])
                   for pools in by_cost.values() for a,b in combinations(pools,2)}
        out[name] = dict(layouts=energy.shape[1],rows=observations,matched=matched)
    require(not ids,"unexpected budget")
    return dict(job=info["job"],seeds=list(SEEDS),**out,
                notes=["First estimate uses the primary draw, wide uses a different draw on its first 1,024 layouts.",
                       "Accuracy reuses nested prefixes. Standalone timings include solver, reads and selection.",
                       "All timings use warm development batches, single GH200, six pairs per solver fit.",
                       "Interaction gains and losses count positive and negative fit-layout differences in differences."])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    data = report()
    p.parse_args().out.write_text(json.dumps(data,allow_nan=False,indent=2,sort_keys=True)+"\n")
    for group in ("main","wide"):
        for tag,r in data[group]["rows"].items():
            print(group,tag,*(round(v["pct"],3) for v in r["strict"].values()),
                  *(round(np.mean(t),2) for t in r["timing_ms"].values()))
    print(data["main"]["matched"]["4_84-8_42"])
