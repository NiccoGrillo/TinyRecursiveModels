"""Reproduce the additional upper-depth test from grid-free frozen observations."""
import json
from itertools import product

import numpy as np
from .report import FILES,HERE,N,SEEDS,SIZE,POOLS,cohort,digest,paired,read


def play(score,pc,stop,cap,tickets,allocation,early):
    """No answer labels. Each controlled comparison reuses identical width-64 states."""
    size = len(score)
    assert size%SIZE==0 and score.shape==(size,121) and pc.shape==(size,2)
    assert cap in (30,126) and allocation in ("round","focus","order")
    remaining = np.full(size//SIZE,tickets,dtype=int)
    depth = np.zeros(size,dtype=int)
    work = np.full(size,6,dtype=int)
    winner = np.zeros(size,dtype=int)
    best = score[:,0].copy()
    active = ~stop
    all_rows = np.arange(size)
    for _ in range(tickets):
        if not (active.reshape(-1,SIZE).any(1)&(remaining>0)).any():
            break
        priority = score[all_rows,depth] if allocation!="order" else np.zeros(size)
        priority = np.where(active,priority,-np.inf).reshape(-1,SIZE)
        if allocation=="round":
            order = np.argsort(-priority,axis=1,kind="stable")
            chosen = (np.argsort(order,axis=1)<remaining[:,None]).reshape(-1)&active
        else:
            top = priority.argmax(1)
            chosen = np.zeros(size,dtype=bool)
            pooling = np.flatnonzero(remaining>0)
            chosen[pooling*SIZE+top[pooling]] = True
            chosen &= active
        remaining -= chosen.reshape(-1,SIZE).sum(1)
        pair = chosen & (work==6) & early
        for obs in (0,1):
            ids = np.flatnonzero(pair & (pc[:,obs]>best))
            winner[ids] = 121+obs
            best[ids] = pc[ids,obs]
        go = np.flatnonzero(chosen & ~pair)
        for _ in range(4):
            depth[go] += 1
            g = score[go,depth[go]]
            better = go[g>best[go]]
            winner[better] = depth[better]
            best[better] = score[better,depth[better]]
        work[chosen] += 4
        active[chosen] = (best[chosen]<.98)&(work[chosen]<cap)
    assert (work<=cap).all() and (remaining>=0).all()
    assert np.array_equal(work.reshape(-1,SIZE).sum(1),SIZE*6+4*(tickets-remaining))
    assert np.array_equal(work-6-depth,4*early*(work>6))
    return work,depth+6,winner


def rewards(data):
    """Checkpoint six only. The reader stops at the end of each funded action."""
    score,pc = data["score"],data["pc"]
    solved,child = data["counts"]==81,data["pair"]==81
    y = np.zeros((len(score),2))
    for action in (0,1):
        best = score[:,0].copy()
        exact = solved[:,0].copy()
        active = ~data["stop"]
        for h in range(3):
            if action==1 and h==0:
                values,hits = pc,child
            else:
                start = 1+4*(h-action)
                values,hits = score[:,start:start+4],solved[:,start:start+4]
            for j in range(values.shape[1]):
                update = active & (values[:,j]>best)
                exact[update] = hits[update,j]
                best[update] = values[update,j]
            active &= best<.98
            y[:,action] += exact/3
    return y


def predict(data):
    active = ~data["stop"]
    target = rewards(data)[active]
    delta = target[:,1]-target[:,0]
    def corr(y,x):
        if np.ptp(x)<1.e-10 or np.ptp(y)<1.e-10:
            return None
        return float(np.corrcoef(y,x)[0,1])
    summary = dict(active=len(target),better=int((delta>0).sum()),worse=int((delta<0).sum()),
            fixed=target.mean(0).tolist(),oracle=float(target.max(1).mean()),models={})
    for key in ("depth","bin",*map(str,SEEDS)):
        v = data["v"+key][active].astype(float)
        d = v[:,1]-v[:,0]
        act = d>0
        summary["models"][key] = dict(absolute_mse=((v-target)**2).mean(),advantage_mse=((d-delta)**2).mean(),
              corr_serial=corr(target[:,0],v[:,0]),corr_advantage=corr(delta,d),
              offers=int(act.sum()),value=float(np.where(act,target[:,1],target[:,0]).mean()),
              better_probed=int((act&(delta>0)).sum()),worse_probed=int((act&(delta<0)).sum()))
    return summary


def contrast(a,b):
    # A single deterministic policy occupies the same three columns as other controls.
    def stack(x):
        return np.repeat(x[:,None],3,1)
    outcome = paired(stack(a),stack(b))
    for key in ("gain","loss","net"):
        outcome[key] = outcome[key][0]
    return outcome


def summarize(data,parts):
    study = cohort(parts,"64")
    assert np.array_equal(study["exit"],data["stop"])
    assert np.array_equal(study["first_pair"],data["pair"])
    assert np.array_equal(study["first"],data["counts"][:,0])
    assert np.array_equal(study["at30"],data["counts"][:,24])
    exact = data["counts"]==81
    first = np.where(exact.any(1),exact.argmax(1)+6,-1)
    assert np.array_equal(study["first_exact"],np.where(first>30,-1,first))
    latest = np.where(exact.any(1),126-exact[:,::-1].argmax(1),-1)
    scores = data["score"]
    ix = np.arange(N)
    best = scores.argmax(1)
    time = {}
    for step in (6,9,16,30,62,126):
        index = scores[:,:step-5].argmax(1)
        time[step] = dict(last=int(exact[:,step-6].sum()),reader=int(exact[ix,index].sum()),
                    ever=int(((first>0)&(first<=step)).sum()))
    groups = {}
    for lo,hi in ((6,6),(7,16),(17,30),(31,62),(63,126)):
        sub = (first>=lo)&(first<=hi)
        groups[f"{lo}-{hi}"] = dict(n=int(sub.sum()),final=int((sub&exact[:,-1]).sum()),
              kept=int((sub&exact[ix,best]).sum()),never_again=int((sub&(first==latest)).sum()),
              stable_after_first=int((sub&((exact.sum(1)+first)==127)).sum()))
    report = dict(trajectory=time,windows=groups,first_action=predict(data),budgets={})
    # Post hoc description of overlap with the original 9-mean, peak-30 experiment.
    overlap = {}
    for arm in ("early","cycle","learn-17","learn-43","learn-107"):
        runs = np.concatenate([r["fixed"]["64"]["tables"]["48"][arm] for r in parts])
        off = (runs[:,0]==81)&~exact[:,:25].any(1)
        overlap[arm] = dict(missed_to_30=int(off.sum()),
                       recovered_later=int((off&exact[:,25:].any(1)).sum()),
                       absent_to_126=int((off&~exact.any(1)).sum()))
    report["post_hoc_overlap"] = overlap
    report["losses_after_exact"] = int((exact[:,:-1]&~exact[:,1:]).sum())
    report["extra_comparisons"] = {}
    counts = np.concatenate((data["counts"],data["pair"]),1)
    for average,tickets in ((9,48),(16,160)):
        outcomes,stats = {},{}
        for early,cap,rule in product((False,True),(30,126),("round","focus","order")):
            prefix = "early" if early else "serial"
            name = f"{prefix}-{rule}-{cap}"
            work,depth,index = play(scores,data["pc"],data["stop"],cap,tickets,rule,early)
            result = counts[ix,index]
            if cap==30 and rule=="round" and tickets==48:
                locked = np.concatenate([r["fixed"]["64"]["tables"]["48"][prefix] for r in parts])
                assert np.array_equal(locked[:,:3],np.stack((result,work,depth),1))
                assert np.array_equal(locked[:,4],np.where(index>=121,index-96,index))
            yes = result==81
            outcomes[name] = yes
            stats[name] = dict(exact=int(yes.sum()),percent=yes.mean()*100,mean=work.mean(),
                  peak=int(work.max()),no_followup=int((~data["stop"]&(work==6)).sum()),
                  past30=int((depth>30).sum()),past62=int((depth>62).sum()),
                  late_winner=int((yes&(index>24)&(index<121)).sum()),
                  new_from_late=int((yes&(index>24)&(index<121)&(first>30)).sum()))
            base = outcomes[prefix+"-round-30"]
            capped = outcomes[f"{prefix}-{rule}-30"]
            comparison = stats[name]
            comparison.update(versus_round_30=contrast(yes,base),versus_same_30=contrast(yes,capped))
            comparison["late_new_vs_same"] = int((yes&~capped&(index>24)&(index<121)&(first>30)).sum())
            comparison["late_new_vs_round"] = int((yes&~base&(index>24)&(index<121)&(first>30)).sum())
        report["budgets"][average] = stats
        base = outcomes["serial-round-126"]
        once = outcomes["early-round-126"]
        report["extra_comparisons"][average] = dict(serial_native=contrast(base,exact[:,10]),
            early_native=contrast(once,exact[:,10]),early_serial=contrast(once,base),
            round_focus=contrast(base,outcomes["serial-focus-126"]))
    return report


def main():
    meta = json.loads((FILES/"track.json").read_text())
    assert meta["fit"]==digest(FILES/"fit.json")
    assert meta["outcome"]==digest(FILES/"track.npz")
    assert meta["data"]["fresh"]==json.loads((HERE/"cohort.json").read_text())["held_sha"]
    for k,v in meta["sources"].items():
        assert v==digest(HERE/k)
    with np.load(FILES/"track.npz",allow_pickle=False) as io:
        data = dict(io)
    report = summarize(data,read())
    (FILES/"deep.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report["trajectory"])
    for avg,policies in report["budgets"].items():
        print(avg,{k:v["exact"] for k,v in policies.items()})


if __name__=="__main__":
    main()
