"""Confirm short-depth selection and linked histories on a fresh isolated split."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from branches import load_base, prime
from budget import visible, generate
from collect import simulate
from feedback import verify, SCORER
from fit import forward
from history import BASE_SEEDS, FIT_SEEDS, READERS, STEPS, model_for, pairwise
from io_utils import start, digest, table, save_json
from longfit import code, BANK, DIGEST
from metrics import score

HERE = Path(__file__).resolve().parent
BATCH, HALF = 16,8192


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_text())


def models(root):
    cfg = read(root/"config.json")
    done = read(root/"done.json")
    # Training included the original inference-only files in its package digest.
    fit_code = code()
    fit_code["budget.py"] = "51e503400c99c497e4674abbde00ffead3a2b8b089dd9a87d0e4db37bbdd95f3"
    fit_code["longscore.py"] = "30ba8b71c4a9fa31c63caaadd2d51bc8830698e2d9bb8953338ec106285459d5"
    require(cfg==done["config"] and cfg["code"]==fit_code and cfg["bank"]==BANK and
            cfg["bank_sha"]==DIGEST and cfg["steps"]==STEPS,"training provenance")
    expected = [(s,r) for s in FIT_SEEDS for r in READERS]
    result = {}
    for (s,r),m in zip(expected,done["fits"],strict=True):
        f = root/f"{s}_{r}_{STEPS}.pt"
        require((m["seed"],m["arm"],m["steps"])==(s,r,STEPS) and
                digest(f)==m["ema_sha"],"reader hash")
        raw = torch.load(f,weights_only=True,map_location="cpu")
        require((raw["config"],raw["schedule"],raw["arm"],raw["seed"],raw["step"])==
                (cfg,m["schedule"],r,s,STEPS),"final checkpoint")
        net = model_for(r,s).eval()
        net.load_state_dict(raw["ema"],strict=True)
        result[s,r] = net
    return result


def short(model,x,y,e):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        d = visible(model,x,y,e,8,42)
    return d.choose(),torch.isfinite(d.score).all()


def benchmark(base,dev,readers,seed):
    """Warm standalone runs. The short case generates no states beyond step 42."""
    x = dev[:BATCH]
    e,y,_ = simulate(base,x,seed)
    u,v = generate(base,x,8,42,seed)
    require(torch.equal(u,e[:,:8]) and torch.equal(v,y[:,:8]),"short prefix mismatch")
    for s in FIT_SEEDS:
        m = readers[s,"private"]
        whole = forward(m,x,y,e)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            ref = visible(m,x,y,e,8,168)
        require(torch.equal(whole.score,ref.score) and torch.equal(whole.keep,ref.keep),
                "private parity")
    names = ("short","archive","terminal")
    rows = torch.arange(BATCH,device="cuda")
    def run(i,method):
        x = dev[i*BATCH:(i+1)*BATCH]
        tick = seed+100*i
        if method=="short":
            e,y = generate(base,x,8,42,tick)
            pick,_ = short(readers[FIT_SEEDS[i%4],"private"],x,y,e)
            return y[rows,pick]
        return simulate(base,x,tick,method=="archive")[2]
    for name in names:
        run(0,name)
    torch.cuda.synchronize()
    stats = {k:dict(seconds=[],extra_bytes=[]) for k in names}
    for i in range(12):
        start = i%3
        for method in names[start:]+names[:start]:
            torch.cuda.reset_peak_memory_stats()
            pre = torch.cuda.memory_allocated()
            tick = time.perf_counter()
            run(i,method)
            torch.cuda.synchronize()
            stats[method]["seconds"].append(time.perf_counter()-tick)
            stats[method]["extra_bytes"].append(torch.cuda.max_memory_allocated()-pre)
    return stats


def select(readers,x,y,e):
    # Process the prefix independently. Later nominees cannot suppress an early duplicate.
    prefix = []
    finite = []
    for s in FIT_SEEDS:
        ids,ok = short(readers[s,"private"],x,y[:,:8].contiguous(),e[:,:8].contiguous())
        prefix.append(ids)
        finite.append(ok)
    decisions = []
    for r in readers.values():
        d = forward(r,x,y,e)
        finite.append(torch.isfinite(d.score).all() & d.keep.any(1).all())
        decisions.append(d)
    require(bool(torch.stack(finite).all()),"nonfinite output")
    require(all(torch.equal(d.keep,decisions[0].keep) for d in decisions),"duplicate mismatch")
    stack = lambda a:torch.stack(a,1).cpu().numpy()
    return dict(short=stack(prefix).astype("uint8"),full=stack([d.choose() for d in decisions]).astype("uint8"),
                keep=decisions[0].keep.cpu().numpy(),rank=stack([d.score for d in decisions]),
                e=e.cpu().numpy(),grids=y.cpu().numpy())


@torch.no_grad()
def main(data,run,job,seed,part):
    require(seed in BASE_SEEDS and part in ("first","last") and job.isdecimal(),"wrong shard")
    start(run,93152)
    config = read(HERE/"fresh.json")["test"]
    # Preserve the training manifest. The test digest comes only from the independent audit.
    path = data/"test.csv"
    require(digest(path)==config["sha256"] and config["rows"]==2*HALF,"new split")
    sources = code()
    readers = models(data.parent/"readers"/job)
    base = load_base(data,seed).cuda().eval()
    # The released attention kernel validates derivatives before inference.
    with torch.enable_grad():
        prime(base)
    offset = 0 if part=="first" else HALF
    clock = benchmark(base,table(data,"dev","question"),readers,9533000+seed)
    print("verified timings",seed,part)
    inputs = fresh_table(path,"question",offset)
    tic = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    batches = []
    for i in range(0,HALF,BATCH):
        x = inputs[i:i+BATCH]
        e,y,_ = simulate(base,x,9510000+seed+100*((offset+i)//BATCH))
        batches.append(select(readers,x,y,e))
        if (i+BATCH)%512==0 or i==0:
            print("recorded",i+BATCH,round(time.perf_counter()-tic,2))
    arr = {k:np.concatenate([b[k] for b in batches]) for k in batches[0]}
    del batches
    secs = time.perf_counter()-tic
    pred = arr.pop("grids")
    score_file = run/"selections.npz"
    np.savez_compressed(score_file,**arr)
    receipt = digest(score_file)
    print("decisions complete",receipt)
    # No label-dependent operation precedes this point.
    verify()
    from evaluators import maze_path
    targets = fresh_table(path,"answer",offset)
    labels = score(pred[None],inputs.cpu().numpy(),targets.cpu().numpy(),maze_path)
    keep = torch.as_tensor(arr["keep"],device="cuda")
    valid = torch.as_tensor(labels["strict"][0],device="cuda")
    from reader import Decision
    rank = torch.as_tensor(arr.pop("rank"),device="cuda")
    errors = torch.stack([pairwise(Decision(a,None,None,keep),valid)
                          for a in rank.unbind(1)],1)
    export = {k:v[0] for k,v in labels.items() if k!="first"}
    np.savez_compressed(run/"groups.npz",**arr,**export,ordering=errors.cpu().numpy())
    np.savez_compressed(run/"private.npz",grids=pred)
    save_json(run/"score.json",dict(code=sources,scorer=SCORER,seed=seed,part=part,job=run.name,
         table=config["sha256"],fit=job,fit_sha=digest(data.parent/"readers"/job/"done.json"),
         root=9510000+seed,offset=offset,n=HALF,batch=BATCH,readers=list(READERS),fits=list(FIT_SEEDS),
         timing=clock,seconds=secs,peak=torch.cuda.max_memory_allocated(),selections_sha=receipt,
         grids_sha=digest(run/"private.npz"),groups_sha=digest(run/"groups.npz")))
    print("complete",run.name)


def fresh_table(path,field,offset):
    from backbone import ALPHABET
    import csv
    import itertools
    require(field in ("question","answer"),"field")
    codebook = bytes((ALPHABET.find(chr(i))+1 for i in range(256)))
    with path.open(newline="") as src:
        rows = itertools.islice(csv.DictReader(src),offset,offset+HALF)
        raw = b"".join(row[field].encode("ascii") for row in rows).translate(codebook)
    array = np.frombuffer(raw,np.uint8).reshape((HALF,900))
    require(array.min()>0,"token")
    return torch.as_tensor(array.copy(),device="cuda",dtype=torch.long)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]),sys.argv[5])
