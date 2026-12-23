"""Retrospective W1 analysis only. Run at the normalized root on Isambard.

Read existing decisions and grades on CPU. No solver run, latency estimate,
new training, or effect of actually steering a trajectory is implied.
"""
import hashlib
import json
from pathlib import Path

import numpy as np


RECEIPTS = "558b65f8f81bd04bfac1ec6358042b4d0c8b597296c76db9efe3f53f454fa9b8"
SEALED = "2cb7b83ffa38947a567ae1d2849e2f137a5bdab32349d92f3148417ea46b21e1"
SEEDS = (17, 53, 107)
N = 1000


def require(test):
    if not test:
        raise ValueError("unverified W1 prefix replay")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pick(keys, energy, scores):
    """Lowest energy for duplicates. Then highest score, earliest index on ties."""
    require(keys.shape==scores.shape==energy.shape and keys.ndim==2
            and np.isfinite(scores).all() and np.isfinite(energy).all())
    same = keys[:,:,None]==keys[:,None,:]
    winner = np.where(same,energy[:,None,:],np.inf).argmin(2)
    return np.where(winner==np.arange(keys.shape[1]),scores,-np.inf).argmax(1)


def panels(root):
    job = root/"9848425"
    require(sha(job/"receipts.sha256")==RECEIPTS and sha(job/"sealed.json")==SEALED)
    receipt = {n:h for h,n in (s.split() for s in (job/"receipts.sha256").read_text().splitlines())}
    seal = json.loads((job/"sealed.json").read_text())
    require(seal["metrics"]==["exact","strict","shortest"])

    def load(name):
        require(sha(job/name)==receipt[name])
        return np.load(job/name,allow_pickle=False)

    with load("outcomes.npz") as f:
        targets = {k:f[k] for k in ("w8d21","w8d42","save_w8d42","w16d21")}
    for r in range(3):
        with load("grade-%d.npz"%r) as f:
            flags = f["flags"]
            require(flags.shape==(N,264,3) and flags.dtype==np.bool_)
        for i,seed in enumerate(SEEDS):
            parent = seal["fits"][i]
            path = root/parent["job"]/"bank"/("panel-%d.npz"%r)
            require(parent["seed"]==seed and parent["panels"][r]==dict(repeat=r,sha256=sha(path)))
            with np.load(path,allow_pickle=False) as f:
                grids = np.concatenate((f["y21"],f["y42"]),axis=1)
                energy = np.concatenate((f["e21"],f["e42"]),axis=1)
            require(grids.shape==(N,64,900) and grids.dtype==np.uint8)
            # Equality signatures within each puzzle only.
            keys = np.empty((N,64),dtype=np.int16)
            for j,row in enumerate(grids):
                seen = {}
                keys[j] = [seen.setdefault(g.tobytes(),k) for k,g in enumerate(row)]
            del grids
            name = "decisions-%d-%d.npz"%(r,seed)
            require(seal["decisions"][r*3+i]==dict(name=name,sha256=receipt[name]))
            with load(name) as f:
                scores = np.concatenate((f["w32d21_score"],f["w32d42_score"]),axis=1)
                initial = f["w8d21_score"]
                selected = f["w8d21_picks"][:,0]
                grades = flags[:,88*i:88*i+64,1]
                for label,cols in (("w8d21",np.arange(8)),("w8d42",np.arange(32,40)),
                                   ("save_w8d42",np.r_[0:8,32:40]),("w16d21",np.arange(16))):
                    idx = pick(keys[:,cols],energy[:,cols],f[label+"_score"])
                    expected = targets[label][i,r]
                    require(np.array_equal(idx,f[label+"_picks"][:,0])
                            and np.array_equal(grades[np.arange(N),cols[idx]],expected[:,0,1])
                            and np.array_equal(grades[:,cols].any(1),expected[:,-1,1]))
                require(np.array_equal(f["w16d21_score"][:,:8], f["save_w8d42_score"][:,:8]))
                # Use original 16-grid packs for the first block, including all controls.
                # Other blocks use 32-grid packs consistently.
                first_scores = scores.copy()
                first_scores[:,:16] = f["w16d21_score"]
                first_scores[:,32:40] = f["save_w8d42_score"][:,8:]
            yield keys,energy,scores,grades,initial,selected,first_scores


def replay(keys,energy,packed,grades,initial,selected,first_scores):
    """Use one saved block of eight at a time. Rank raw scores before deduplication.

    Future grades only measure outcomes. Fresh uses the first four starts in
    the next block, cycling at the end. Added picks use archived private scores.
    """
    arms = []
    for group in range(4):
        scores = packed if group else first_scores
        start = 8*group
        col = np.arange(start,start+8)
        row = np.arange(len(keys))
        now,later = grades[:,col],grades[:,col+32]
        s = scores[:,col] if group else initial
        order = np.argsort(-s,axis=1,kind="mergesort")
        leader = pick(keys[:,col],energy[:,col],s)
        if group==0:
            require(np.array_equal(leader,selected))
        present = now.any(1)
        late = ~present & later.any(1)
        ordered = later[row[:,None],order]
        current = now[row,leader]
        future = later[row,leader]
        sorted_s = s[row[:,None],order]
        block = dict(initial=present, initial_return=current, final=later.any(1), late=late,
                     late_favorite=late & future, late_lowest=late & ordered[:,-1],
                     late_tie=late & (sorted_s[:,3]==sorted_s[:,4]),
                     sole=late & (later.sum(1)==1), preserved=current & future)
        add = dict(high=start+32+np.sort(order[:,:4],axis=1),
                   low=start+32+np.sort(order[:,4:],axis=1),
                   fresh=np.arange(4)+8*((group+1)%4), all=col+32)
        for k,extra in add.items():
            cols = np.concatenate([np.broadcast_to(col,now.shape),
                                   np.broadcast_to(extra,(len(keys),extra.shape[-1]))],axis=1)
            ids = row[:,None],cols
            idx = pick(keys[ids],energy[ids],scores[ids])
            hit = grades[row,cols[row,idx]]
            found = grades[ids].any(1)
            block[k+"_found"] = found
            block[k+"_returned"] = hit
            block[k+"_rescues"] = found & ~present
            block[k+"_sole"] = found & block["sole"]
            block[k+"_retrieved_rescues"] = ~present & hit
            block[k+"_spoiled"] = current & ~hit
            block[k+"_repaired"] = ~current & hit
            block[k+"_spoiled_by_added_pick"] = current & ~hit & (idx >= 8)
            block[k+"_spoiled_by_previous_pick"] = current & ~hit & (idx < 8)
        arms.append(block)
    return {k:np.stack([b[k] for b in arms]) for k in arms[0]}


def paired(a,b):
    # Repeated observations of each public maze stay together.
    d = a.astype(np.int8)-b
    sums = d.reshape(-1,N).sum(0)
    values,counts = np.unique(sums,return_counts=True)
    draws = np.random.default_rng(2145307).multinomial(N,counts/N,size=50000)
    ci = np.quantile((draws@values)*(100./d.size),[.025,.975])
    return dict(gain=int((d>0).sum()),loss=int((d<0).sum()),net_pp=round(100.*d.mean(),5),
                descriptive_ci95_pp=ci.round(5).tolist() if np.ptp(sums) else None)


def summarize(rows,groups):
    vals = {k:np.stack([r[k][groups] for r in rows]) for k in rows[0]}
    out = {k:int(v.sum()) for k,v in vals.items()}
    out.update(n=vals["initial"].size, unique_late_mazes=int(vals["late"].any(axis=(0,1)).sum()),
               late_by_seed=vals["late"].reshape(3,3,-1).sum((0,2)).tolist())
    for arm in ("low","high","fresh","all"):
        found,hit = (out[arm+suffix] for suffix in ("_found","_returned"))
        require(out["initial"]+out[arm+"_rescues"]==found and
                out["initial_return"]+out[arm+"_repaired"]-out[arm+"_spoiled"]==hit<=found)
        require(out[arm+"_spoiled"] == out[arm+"_spoiled_by_added_pick"] +
                out[arm+"_spoiled_by_previous_pick"])
        out[arm+"_pct_found_returned_retrieval"] = [round(100.*a/b,5) if b else None
            for a,b in ((found,out["n"]),(hit,out["n"]),(hit,found))]
    for other in ("high","fresh","all"):
        for outcome in ("found","returned"):
            out["low_vs_"+other+"_"+outcome] = paired(vals["low_"+outcome],vals[other+"_"+outcome])
    return out


def audit(root):
    rows, check = [], []
    for p in panels(root):
        a,b = replay(*p), replay(*p[:-1],p[2])
        rows.append(a)
        check.append([int(np.sum(a[arm+"_returned"][0]!=b[arm+"_returned"][0]))
                      for arm in ("low","high","fresh","all")])
    first = summarize(rows,slice(0,1))
    require((first["n"],first["initial"],first["initial_return"],first["final"],first["late"],
             first["all_returned"],first["all_found"])==(9000,8612,8521,8628,18,8556,8630))
    return dict(job="9848425",receipts=RECEIPTS,sealed=SEALED,exploratory=True,
                changed_returns_at_width_32=dict(zip(("low","high","fresh","all"),
                                                     np.sum(check,axis=0).tolist())),
                first=first,additional=summarize(rows,slice(1,4)))


if __name__ == "__main__":
    print(json.dumps(audit(Path("width/jobs")),indent=2,allow_nan=False))
