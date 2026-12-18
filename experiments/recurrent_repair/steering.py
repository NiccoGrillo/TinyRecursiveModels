"""Audit one learned intervention in the full adaptive search. Archived records only."""
import json
import numpy as np
from .report import FILES, ARMS, SEEDS, COUNT, W, B, TRM, REPAIR, ledger, resources, estimate

FIXED = ("current","native","mean","mean-fixed","uncertain","certain","fixed","common","pivot")
ORDER = (*FIXED,*ARMS)


def counts(rows,key,field):
    # Each row of the first axis is one fit, never an additional original.
    def one(name):
        values = np.zeros((W,B),np.int16)
        for j,r in enumerate(rows):
            col = r["policies"][name][field]
            if field in ("correct","work"):
                assert len(col)==B
                values[j] = col
            else:
                assert len(col)==len(r["rows"])
                values[j,r["rows"]] = col
        if field=="work":
            assert (values>=6).all() and (values<=126).all()
            assert ((values-6)%4==0).all() and (values.reshape(-1,64).sum(1)<=1024).all()
        else:
            assert np.isin(values,[0,1]).all()
        return values.ravel()
    if key in FIXED:
        return np.broadcast_to(one(key),(3,COUNT))
    return np.stack([one(key+"-"+str(s)) for s in SEEDS])


def paired(matrix,mask,draws):
    return {k:{name:estimate(matrix[k]-v,mask,draws) for name,v in matrix.items() if k!=name}
            for k in ("pooled","exchange","parent")}


def check(r,e):
    assert r["wave"]==e["index"] and r["parity"] and r["rows"]==e["ids"] and r["hist"]==e["history"]
    assert set(r["order"])==set(r["timing"])=={"current","pooled-17","all"}
    base = r["policies"]["current"]
    assert base["correct"]==e["live"]["current"] and base["work"]==e["work"]
    assert base["post"]==e["post"] and base["grid"]==e["digest"]["current"]
    assert r["timing"]["current"]["calls"]==e["timing"]["current"]["calls"]
    for k,item in r["policies"].items():
        n = len(r["rows"])
        edits = {"current":2,"fixed":2,"mean-fixed":2,"common":4,"pivot":1}.get(k,5)
        assert item["changed"]==2*n*edits and 0<=item["wrong"]<=item["changed"]
        assert np.less_equal(item["both"],item["covered"]).all()
        assert np.flatnonzero(np.asarray(item["work"])>=18).tolist()==r["rows"]
        if k in r["timing"]:
            assert r["timing"][k]["calls"]*64>=sum(item["work"])


def timings(rows,draws):
    times,run = {},{}
    for k in ("current","pooled-17"):
        t = [r["timing"][k] for r in rows]
        sec = np.array([a["seconds"] for a in t])
        times[k] = sec
        active = sum(sum(r["policies"][k]["work"]) for r in rows)
        paid = 64*sum(a["calls"] for a in t)
        number = [len(r["rows"]) for r in rows] if k!="current" else [0]*W
        aux = sum(number)
        auxpad = sum(((n+63)//64)*64 for n in number)
        run[k] = dict(seconds=float(sec.sum()),ms_per_wave=float(1000*sec.mean()),
                  median_ms=float(1000*np.median(sec)),active=active,padded=paid,
                  repair=aux,repair_padded=auxpad,active_macs=active*TRM+aux*REPAIR,
                  paid_macs=paid*TRM+auxpad*REPAIR,per_second=COUNT/float(sec.sum()))
    diff = 1000*(times["pooled-17"]-times["current"])
    return dict(policies=run,ms_delta=float(diff.mean()),
                ms_ci=np.percentile(diff[draws].mean(1),[2.5,97.5]).tolist())


def mechanism(mats,funded):
    # Descriptive accounting on the full cohort. Later budgets are downstream
    # of the intervention, so these partitions cannot identify direct effects.
    def delta(k):
        return mats[k]["pooled"]-mats[k]["current"]
    past,final = delta("post"),delta("correct")
    def count(mask):
        return (mask&funded).sum(1).tolist()
    dist = {}
    for key,mask in (("won_early",past>0),("lost_early",past<0),
                     ("both_missed",(mats["post"]["current"]==0)&(mats["post"]["pooled"]==0)),
                     ("both_solved",(mats["post"]["current"]==1)&(mats["post"]["pooled"]==1))):
        dist[key] = dict(n=count(mask),final_wins=count(mask&(final>0)),
                         final_losses=count(mask&(final<0)),step_delta=(delta("work")*mask).sum(1).tolist())
    assert np.array_equal(sum(np.array(row["n"]) for row in dist.values()),[funded.sum()]*3)
    assert np.array_equal(sum(np.array(row["final_wins"])-np.array(row["final_losses"])
                              for row in dist.values()),final.sum(1))
    return dist


def aggregate(rows,other):
    assert len(rows)==len(other)==W
    for r,e in zip(rows,other,strict=True):
        check(r,e)
    mats = {f:{k:counts(rows,k,f) for k in ORDER} for f in ("correct","post","covered","work")}
    funded = mats["work"]["current"][0]>=18
    draws = np.random.default_rng(18121).integers(0,W,(10000,W))
    results = dict(funded=int(funded.sum()),timing=timings(rows,draws),stages=mechanism(mats,funded))
    for f,group in mats.items():
        results[f] = {k:v.astype(np.int64).sum(1).tolist() for k,v in group.items()}
    for f in ("correct","post","covered"):
        results[f+"_contrasts"] = paired(mats[f],np.ones(COUNT,bool) if f=="correct" else funded,draws)
    # Pooled vs fixed, common and pivot are diagnostics of the seed 17 policy only.
    results["seed17"] = {}
    for k in ("fixed","common","pivot"):
        delta = (mats["correct"]["pooled"][0]-mats["correct"][k][0])
        item = estimate(np.broadcast_to(delta,(3,COUNT)),np.ones(COUNT,bool),draws)
        for tag in ("wins","losses","net"):
            item[tag] = item[tag][0]
        results["seed17"][k] = item
        # These ablations have no corresponding fits for seeds 47 and 83.
        for f in ("correct","post","covered"):
            for contrasts in results[f+"_contrasts"].values():
                del contrasts[k]
    delta = mats["correct"]["pooled"]-mats["correct"]["current"]
    assert not delta[:,~funded].any()
    coverage = mats["covered"]["pooled"]-mats["covered"]["current"]
    results["coverage_split"] = {str(i):dict(n=((coverage==i)&funded).sum(1).tolist(),
            net=(delta*(coverage==i)).sum(1).tolist()) for i in (-1,0,1)}
    c = results["correct_contrasts"]
    def wins(k,arms):
        return all(c[k][a]["positive"] for a in arms)
    results["gates"] = dict(utility=wins("pooled",("current","mean","mean-fixed","uncertain","certain")),
                           summary=wins("pooled",("parent",)),
                           exchange=wins("exchange",("parent","pooled","independent","static")))
    return results


def main():
    sections = {k:ledger(k)[0] for k in ("bank","train","pilot")}
    sections["evaluate"],tests = ledger("evaluate")
    sections["proposal"],data = ledger("proposal")
    assert all(r["option"]=="shift-4" for r in data)
    report = aggregate([w for r in data for w in r["waves"]],[w for r in tests for w in r["waves"]])
    report["resources"] = resources(sections)
    report["examples"] = {}
    for r in data:
        for k,v in r["examples"].items():
            report["examples"].setdefault(k,v)
    (FILES/"steering.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for k in ("correct","post","covered","gates","resources"):
        print(k,report[k])


if __name__=="__main__":
    main()
