"""Recheck the earlier reference policy and measure actual single-copy alternatives."""
from hashlib import sha256
import gzip
import json

import numpy as np
from .confirm import FILES,HERE,N,BOOT,contrast,digest,read,times


def main():
    source = read()
    ledger = json.loads((FILES/"lane-jobs.json").read_text())
    for name,value in ledger["hashes"].items():
        assert value==digest(FILES/name)
    parts = []
    for i,original in enumerate(source):
        r = json.loads(gzip.decompress((FILES/f"lanes-{i}.json.gz").read_bytes()))
        for key in ("device","torch","ids","checkpoint","config","fresh","shard"):
            assert r[key]==original[key]
        for k,v in r["sources"].items():
            assert v==digest(HERE/k)
        track = np.asarray(original["track"],dtype=np.uint8)
        assert [sha256(track[t:t+64,:81].tobytes()).hexdigest() for t in range(0,1024,64)]==r["track"]
        for mode in ("fixed","live"):
            old = np.array(original[mode]["cycle"])
            new = np.array(r[mode]["pair"])
            assert np.array_equal(old[:,:3],new[:,:3])
            assert np.array_equal(old[:,3],(1<<new[:,3])-1)
            assert np.array_equal(new[:,4],np.where(old[:,4]<121,old[:,4],
                   old[:,4]-2*((old[:,4]-121)//6)))
        parts.append(r)
    first = np.concatenate([r["track"] for r in source])
    stop = np.concatenate([r["exit"] for r in source])
    output = dict(n=N,peak_cuda=max(r["peak_cuda"] for r in parts))
    for mode in ("fixed","live"):
        raw = {a:np.concatenate([r[mode][a] for r in parts]) for a in parts[0][mode]}
        pair = raw["pair"]
        metric = {}
        for a,b in raw.items():
            n,w,d,t,k = b.T
            assert np.array_equal(w,d+t*(4 if a=="pair" else 2))
            assert (w<=126).all() and (w.reshape(-1,64).sum(1)<=1024).all()
            assert (w[stop]==6).all() and (first[stop,0]==n[stop]).all()
            gap = 4 if a=="pair" else int(a[-1])
            assert ((d==6+t*gap)|(d==6+(t-1)*gap)).all()
            trial = k>=121
            assert (k[~trial]<=d[~trial]-6).all()
            stage = (k[trial]-121)//gap
            assert (stage<t[trial]).all()
            if mode=="fixed":
                assert np.array_equal(n[~trial],first[np.arange(N)[~trial],k[~trial]])
            rec = dict(exact=int((n==81).sum()),percent=100*(n==81).mean(),mean=w.mean(),depth=d.mean(),
                       peak=int(w.max()),offers=int(t.sum()),correct_trial=int((trial&(n==81)).sum()),
                       pair_minus=contrast(pair[:,0]==81,n==81))
            if mode=="live":
                ms = np.concatenate([r["ms"][a] for r in parts])
                rec.update(times(ms))
                diff = np.concatenate([r["ms"]["pair"] for r in parts])-ms
                rec["pair_faster_pools"] = int((diff<0).sum())
                rec["mean_pair_minus_ms_ci"] = np.quantile(
                    np.einsum("ij,j->i",BOOT,diff)/len(diff),[.025,.975]).tolist()
                rec["calls"] = np.concatenate([r["calls"][a] for r in parts]).mean()
            metric[a] = rec
        output[mode] = metric
    # The reference visits a subset of the recorded checkpoints. Each pair corresponds to
    # d=0,4,...,56; odd intermediate checkpoints were only available to denser schedules.
    bought = np.concatenate([r["fixed"]["pair"] for r in parts])[:,3]
    scores = np.concatenate([r["hits"] for r in parts]).astype(bool)[:,0:30:2]
    allowed = np.arange(15)[None,:]<bought[:,None]
    hit = (scores & allowed[...,None]).any(1)
    output["coverage"] = dict(visited=int(allowed.sum()),parents=int((bought>0).sum()),
            top_only=int((hit[:,0]&~hit[:,1]).sum()),second_only=int((hit[:,1]&~hit[:,0]).sum()),
            both=int(hit.all(1).sum()),neither=int(((bought>0)&~hit.any(1)).sum()))
    output["pass"] = all(output["fixed"][a]["pair_minus"]["ci"][0]>0 and
                         output["live"][a]["pair_minus"]["pp"]>0 for a in metric if a!="pair")
    (FILES/"lane-report.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print("Pair reproduces both modes. Material benefit over all single-lane controls",output["pass"])
    for mode in ("fixed","live"):
        print(mode,{a:v["exact"] for a,v in output[mode].items()})


if __name__=="__main__":
    main()
