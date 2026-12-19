"""Exploratory: timing of catch-up, shorter horizon and conditional scheduling.

Only archived tensors of outcomes, hashes and individual resource charges enter.
The endpoint and thresholds in the predeclared internal decision are unchanged.
"""
import json
import numpy as np
from .diagnostics import loads
from .report import (EVIDENCE, W, B, FIXED, LEARNED, SERIAL, READER, REPAIR, TRM,
                     data_grid, contrast, masks, totals, charges)


def transitions(a,b,hard):
    # Three states at each stage: A only, B only, or a tie. Resolve ties by level.
    first,last = a["post"]*2+b["post"],a["correct"]*2+b["correct"]
    pairs = np.where(hard[None],first*4+last,16)
    table = np.stack([np.bincount(v.ravel(),minlength=17)[:16].reshape(4,4) for v in pairs])
    assert np.all(table.sum((1,2))==hard.sum())
    # Rows and columns both use [neither, rival, paired, both].
    assert np.array_equal(table[:,2,:].sum(1)-table[:,1,:].sum(1),
                          ((a["post"]-b["post"])*hard).sum((1,2)))
    assert np.array_equal(table[:,:,2].sum(1)-table[:,:,1].sum(1),
                          ((a["correct"]-b["correct"])*hard).sum((1,2)))
    return dict(by_seed=table.tolist(),summed=table.sum(0).tolist())


def allocation(waves):
    def fields(k,f):
        g = "serial" if k==SERIAL else "joint"
        return np.array([w[g]["policies"][k][f] for w in waves])
    u,v = [fields(k,"work") for k in ("frozen",SERIAL)]
    a,b = [fields(k,"correct").astype(bool) for k in ("frozen",SERIAL)]
    for w in waves:
        x,y = w["joint"],w["serial"]
        for k in ("ids","prefix","natural","responses","prior","released","early_errors"):
            assert x[k]==y[k]
        for k in ("proposal","a","release_a","exact","post","errors","repeated"):
            assert x["policies"]["frozen"][k]==y["policies"][SERIAL][k]
    diff = v-u
    skip,more = diff<0,diff>0
    assert np.all((u[skip]==10)&(v[skip]==8))
    assert np.all(a[~more]==b[~more])
    pool = lambda arr: arr.reshape(-1,64).sum(1)
    beneficiaries = pool(more)>0
    assert np.all(pool(u)[beneficiaries]==1024)
    assert np.all(pool(diff)<=0)
    assert u.shape==v.shape==(W,B)
    win,loss = b&~a,a&~b
    assert np.all(diff[win]==4)
    # First paid pair ends at 10, four ordinary steps at 14 and another
    # pair at 18. Hence new work ending at 2 mod 8 was a pair.
    def hist(x):
        values,cts = np.unique(x,return_counts=True)
        return dict(zip(map(str,values),map(int,cts),strict=True))
    example = int(np.flatnonzero(win)[0])
    offset = example//64*64
    sl = slice(offset,offset+64)
    changes = {str(offset+i):[int(p),int(q)] for i,(p,q) in
               enumerate(zip(u.ravel()[sl],v.ravel()[sl],strict=True)) if p!=q}
    return dict(skips=int(skip.sum()),skipped_correct=int(b[skip].sum()),saved=-int(diff[skip].sum()),
                spent=int(diff[more].sum()),net_saved=int((u-v).sum()),recipients=int(more.sum()),
                pools=int(beneficiaries.sum()),additional_steps=hist(diff[more]),
                before=int(a[more].sum()),after=int(b[more].sum()),wins=int(win.sum()),losses=int(loss.sum()),
                winning_work_before=hist(u[win]),winning_pairs=int((v[win]%8==2).sum()),
                winning_blocks=int((v[win]%8==6).sum()),first_index=example,first_pool_changes=changes)


def horizon(waves,k,eligible):
    # Spending before or at the second pair is unchanged by stopping there.
    # Ineligible rows never see another purchase and keep their original result.
    key = k if k in FIXED or k==SERIAL else k+"-101"
    section = "serial" if k==SERIAL else "joint"
    costs = []
    for i,w in enumerate(waves):
        spent = np.asarray(w[section]["policies"][key]["work"])
        assert np.array_equal(spent>=18,eligible[i])
        early = np.minimum(spent,18)
        t = charges(early,key)
        macs = TRM*t["steps"]+REPAIR*t["padded_prior"]+READER*t["padded_correction"]
        costs.append((int(early.sum()),t["steps"],macs))
    active,physical,paid = np.array(costs,dtype=np.int64).sum(0)
    return dict(active=int(active),physical=int(physical),paid_macs=int(paid))


def trace(waves):
    m = masks(waves)
    draws = np.random.default_rng(18181).integers(0,W,(10000,W))
    a = data_grid(waves,"paired")
    def stop(x):
        return np.where(m["eligible"][None],x["post"],x["correct"])
    result = {}
    base = data_grid(waves,"frozen")
    def work(arm):
        names = [arm] * 3 if arm in (*FIXED,SERIAL) else [arm+"-"+str(s) for s in (101,151,211)]
        return np.array([[w["serial" if name==SERIAL else "joint"]["policies"][name]["work"]
                          for w in waves] for name in names])
    for k in (*FIXED,*LEARNED,SERIAL):
        b = a if k=="paired" else data_grid(waves,k)
        early = stop(b)
        row = dict(stopped=totals(early),cost=horizon(waves,k,m["eligible"]),
                   early_difference=contrast(stop(a)-early,m["all"],draws))
        if k not in ("paired",SERIAL):
            row["transitions"] = transitions(a,b,m["hard"])
        if k!=SERIAL:
            # An upper bound on this specific rescue channel, omitting displaced
            # actions, reallocation, archive selection and any speed cost.
            covers = m["hard"][None] & (b["hit"]!=0) & (base["correct"]==0)
            reverse = m["hard"][None] & (base["hit"]!=0) & (b["correct"]==0)
            wk = work(k)
            row["coverage"] = dict(on_frozen_misses=totals(covers),
                    at_26=totals(covers & (work("frozen")>=26)),frozen_on_misses=totals(reverse),
                    reverse_at_26=totals(reverse & (wk>=26)))
            # The later slot is a design choice informed by these observed data.
            # A correct stop is neither necessary nor sufficient for a displaced win.
            row["later_slots"] = {str(t):dict(funded=totals(m["hard"][None] & (wk>=t)),
                alternative_exact=totals(reverse & (wk>=t)),
                alternative_kept=totals(reverse & (base["post"]!=0) & (wk>=t)),
                ends_correct=totals(m["hard"][None] & (wk==t) & (b["correct"]!=0)))
                for t in range(26,123,8)}
        result[k] = row
    assert result["frozen"]["stopped"]==result[SERIAL]["stopped"]
    return dict(serial=allocation(waves),policies=result)


if __name__=="__main__":
    data = trace(loads())
    (EVIDENCE/"pathways.json").write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")
    print(data["serial"])
    for k,v in data["policies"].items():
        print(k,v["stopped"],v["cost"]["active"],round(v["cost"]["paid_macs"]/(W*B*1.e9),3),
              round(v["early_difference"]["pp"],3),np.round(v["early_difference"]["ci"],3))
