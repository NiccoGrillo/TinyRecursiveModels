"""Frozen seven-answer teams. Build once on Isambard, before the C5 fits."""
from pathlib import Path
import json
import sys
import time

import torch

SEED = 17
LIMIT = 8192
GROUPS = (1519,1536,1536)
TRIALS = 2


def select_rows(valid):
    """Use only the fitting range, sorted by a reproducible within-group permutation."""
    v=valid.cpu()
    if v.ndim!=2 or v.shape[1]!=4 or v.dtype!=torch.bool:
        raise ValueError("four source statuses expected")
    masks=(~v.any(1), v.any(1)&~v.all(1), v.all(1))
    gen=torch.Generator().manual_seed(151705)
    ids=[]
    for i,(mask,n) in enumerate(zip(masks,GROUPS,strict=True)):
        q=torch.where(mask[LIMIT:])[0]+LIMIT
        if len(q)<n or (i==0 and len(q)!=n):
            raise ValueError("unexpected training coverage")
        ids.append(q[torch.randperm(len(q),generator=gen)[:n]])
    return torch.cat(ids)


@torch.no_grad()
def build(data,cache,parents,run):
    import c3train as c3
    from io_utils import digest,start,save_json
    from c4_train import frozen
    from pg_cache import source_bank
    start(run,SEED)
    c3.verify()
    if (cache.name,digest(cache/"done.json"))!=c3.CACHES[SEED] or (data/"test.csv").exists():
        raise ValueError("training input")
    bank=c3.load_bank(data,cache,SEED)["train"]
    ids=select_rows(bank["valid"]).cuda()
    if int(ids.unique().numel())!=sum(GROUPS):
        raise ValueError("duplicate training layout")
    # EBR initialization differentiates through a small attention self-test.
    # History collection remains frozen with no outer solver graph.
    with torch.enable_grad():
        base,_=frozen(data,parents,"private")
    base.eval()
    out={k:bank[k][ids] for k in ("x","y")}
    out["ids"]=ids
    origin=311000000
    begin=time.monotonic()
    miss=[]
    for trial in range(TRIALS):
        variants=[]
        for i,chunk in enumerate(ids.split(16)):
            x,y=bank["x"][chunk],bank["y"][chunk]
            draw=origin+trial*100000+i*10
            a=source_bank(base,x,draw,3)
            if i==0:
                again=source_bank(base,x,draw,3)
                if not all(torch.equal(a[k],again[k]) for k in a):
                    raise ValueError("C3 retry replay")
            a["valid"]=c3.strict(x,y,a["grid"].transpose(0,1)[None])[0].T.contiguous()
            variants.append({k:torch.cat((bank[k][chunk],a[k]),1) for k in ("grid","p","valid")})
            if i%32==0 or i+1==len(ids.split(16)):
                print("trial",trial,"batch",i+1,"of",len(ids.split(16)),"seconds",round(time.monotonic()-begin,2),flush=True)
        for k in ("p","grid","valid"):
            out[k+str(trial)]=torch.cat([v[k] for v in variants])
        miss.append(~out["valid"+str(trial)].any(-1))
        del variants
    m=torch.stack(miss,1)
    if m[GROUPS[0]:].any() or not m.any():
        raise ValueError("inconsistent frozen failures")
    summary=dict(job=run.name,seed=SEED,training_origin=c3.signature(SEED),
                 private_job="9781438",code=digest(run/"code.txt"),groups=list(GROUPS),
                 start=origin,draws=TRIALS,layouts=len(ids),misses=m.sum(0).tolist(),
                 distinct_misses=int(m.any(1).sum()),both=int(m.all(1).sum()),
                 seconds=time.monotonic()-begin)
    summary["sha256"]=c3.write(run,"bank.pt",{k:v.cpu() for k,v in out.items()})
    save_json(run/"done.json",summary)
    print("bank complete",summary["sha256"],summary["misses"],summary["both"],flush=True)


def load(path,expected):
    from io_utils import digest
    import c3train as c3
    meta=json.loads((path/"done.json").read_text())
    if (meta["job"]!=path.name or meta["seed"]!=SEED or meta["groups"]!=list(GROUPS)
            or meta["training_origin"]!=c3.signature(SEED)
            or digest(path/"code.txt")!=meta["code"] or digest(path/"bank.pt")!=expected
            or meta["sha256"]!=expected):
        raise ValueError("bank receipt")
    out=torch.load(path/"bank.pt",map_location="cpu",weights_only=True)
    ids=out["ids"]
    if ids.unique().numel()!=sum(GROUPS) or ids.min()<LIMIT or ids.max()>=49152:
        raise ValueError("training rows")
    if not torch.equal(out["p0"][:,:4],out["p1"][:,:4]):
        raise ValueError("different source wave")
    return {k:v.cuda() for k,v in out.items()}


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))
