"""Descriptive rechecks requested after the replication. No training or inference."""
import json
import numpy as np
from .replication_report import FILES, W, B, COUNT, SEEDS, values, ledger, estimate
from .control_report import load


def challenge():
    """When was the extra copy a direct source of a new exact archive?"""
    _,parts = load("control_run",4)
    waves = [w for p in parts for w in p["waves"]]
    result = {}
    for i,seed in enumerate(SEEDS):
        stats = {k:0 for k in ("wins","losses","new_from_b","b_had_errors",
                                "late","failed_first_and_archive","still_unsolved")}
        rivals = ["double-"+str(seed),"double-"+str(SEEDS[(i+1)%3]),"power-"+str(seed)]
        stats["new_release_candidates"] = {k:0 for k in rivals}
        stats["by_stage"] = {"start":0,"trial":0}
        stats["active"] = {k:dict(first_two=0,later=0) for k in ("double","single")}
        stats["already_retired"] = dict(n=0,net=0)
        for w in waves:
            t = w["policies"]
            both,one = [t[k+"-"+str(seed)] for k in ("double","single")]
            for arm,record,charge in (("double",both,4),("single",one,2)):
                spent = np.array(record["work"])-6
                early = np.minimum(spent,2*charge+4)
                stats["active"][arm]["first_two"] += int(early.sum())
                stats["active"][arm]["later"] += int((spent-early).sum())
            stop = np.asarray(one["work"])==8
            assert np.all(np.asarray(both["work"])[stop]==10)
            stats["already_retired"]["n"] += int(stop.sum())
            correct = np.array(both["correct"],bool)
            # Post hoc best-case coverage only. No replacement is made in the solver.
            first_a = both["start"]
            missed = ~(np.array(first_a["prior"],bool)|np.array(first_a["correct"][0],bool))
            for k in rivals:
                rival = t[k]["start"]
                assert first_a["ids"]==rival["ids"]
                stats["new_release_candidates"][k] += int((missed & np.array(rival["correct"][1],bool)).sum())
            delta = correct.astype(int)-np.array(one["correct"],int)
            stats["already_retired"]["net"] += int(delta[stop].sum())
            wins = delta>0
            stats["wins"] += int(wins.sum())
            stats["losses"] += int((delta<0).sum())
            novel,wrong,first = np.zeros((3,B),bool)
            for stage in ("start","trial"):
                r = both[stage]
                a,b = np.array(r["correct"],bool)
                ids = r["ids"]
                prior = np.array(r["prior"],bool)
                took_b = ~prior & ~a & b & np.array(r["post"],bool)
                stats["by_stage"][stage] += int((took_b & wins[ids]).sum())
                novel[ids] |= took_b
                wrong[ids] |= took_b & (np.array(r["errors"][1])>0)
                if stage=="start":
                    first[ids] = ~(a|b)
                else:
                    failed = first[ids] & ~prior
                    stats["late"] += len(ids)
                    stats["failed_first_and_archive"] += int(failed.sum())
                    stats["still_unsolved"] += int((failed & ~correct[ids]).sum())
            stats["new_from_b"] += int((wins & novel).sum())
            stats["b_had_errors"] += int((wins & wrong).sum())
        result[str(seed)] = stats
    return result


def review():
    _,parts = ledger("replicate")
    waves = [w for p in parts for w in p["waves"]]
    draws = np.random.default_rng(18129).integers(0,W,(10000,W))
    delta = (values(waves,"double","correct")-values(waves,"early","correct")
             -values(waves,"parent","correct")+values(waves,"current","correct"))
    # This difference of gains can take values from -2 through 2.
    interaction = estimate(delta,np.ones(COUNT,bool),draws)
    report = dict(overlap={k:interaction[k] for k in ("net","pp","ci")})
    first = {}
    for k in ("current","double"):
        ok,now,covered,extra = (values(waves,k,f,"start").astype(bool)
                               for f in ("before","after","covered","b_only"))
        new = now & ~ok
        def count(x):
            return x.sum(1).tolist()
        first[k] = dict(new=count(new),lost=count(ok&~now),uncovered_new=count(new&~covered),
                        b_only=count(extra))
    report["first"] = first
    time = {}
    for key in ("current","parent-17"):
        ms = 1000*np.array([r["timing"]["double-17"]["seconds"]-r["timing"][key]["seconds"]
                            for r in waves])
        early = np.array([r["order"].index("double-17")<r["order"].index(key) for r in waves])
        time[key] = dict(faster=int((ms<0).sum()),difference=float(ms.mean()),
                         interval=np.percentile(ms[draws].mean(1),[2.5,97.5]).tolist(),
                         by_shard=ms.reshape(4,-1).mean(1).tolist(),
                         by_order=[float(ms[early].mean()),float(ms[~early].mean())])
    report["timing"] = time
    report["challenge"] = challenge()
    return report


if __name__=="__main__":
    result = review()
    (FILES/"review.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result)
