"""Run the post hoc mechanism and wider retry comparison without changing the registered code."""
from time import perf_counter
import json
import gzip

import numpy as np
import torch

from experiments.anchor_revision.trm_data import batch_for,setup
from experiments.adaptive_depth.replicate import arguments
from experiments.adaptive_depth.roll import N
from experiments.decision_stability.model import sha256
from .study import HERE,FILES,execute,validate
from .clock import Log
from .restart import block,direction,select
from .match import run,KINDS

SOURCES = FILES+("match.py","stress.py","stress.slurm","STRESS.md")
ARMS = ["pair","packed"]+[f"{kind}-{seed}" for kind in (*KINDS,"long") for seed in range(3)]


def extended(model,x,seed,pool):
    log = Log()
    gen = torch.Generator(device="cuda").manual_seed(100003*seed+pool)
    work = np.full(N,16,int)
    b = batch_for(x,"cuda")
    grid,halt,_ = block(model,b,model.initial(b))
    elapsed = log.publish(grid,work,16)
    for k in range(4):
        if elapsed>1600:
            break
        ids = np.flatnonzero(halt.cpu().numpy()<0)
        if not len(ids):
            break
        rows = torch.as_tensor(ids,device="cuda")
        copies = rows.repeat_interleave(8)
        obs = {name:v[copies] for name,v in b.items()}
        draws = [torch.randn((N,81,model.config.hidden_size),device="cuda",generator=gen,
                              dtype=torch.float32)[rows] for _ in range(8)]
        state = direction(model,obs,torch.stack(draws,1).flatten(0,1))
        g,q,_ = block(model,obs,state)
        q = q.view(-1,8)
        idx = torch.arange(len(ids),device="cuda")
        which = select(q)
        value = q[idx,which]
        answer = g.view(-1,8,81)[idx,which]
        grid[rows] = torch.where((value>halt[rows])[:,None],answer,grid[rows])
        halt[rows] = torch.maximum(value,halt[rows])
        work[ids] += 128
        elapsed = log.publish(grid,work,16*(k+2))
    assert work.max()<=528
    return log


def one(model,x,arm,pool,check=False):
    if arm=="packed":
        return execute(model,x,arm,pool)
    name,_,s = arm.partition("-")
    seed = int(s or 0)
    if name=="long":
        return extended(model,x,seed,pool)
    torch.cuda.synchronize()
    start = perf_counter()
    out = run(model,x,name,seed,pool,check)
    torch.cuda.synchronize()
    out["ms"] = (perf_counter()-start)*1000
    return out


def score(raw,y):
    if isinstance(raw,Log):
        out = raw.score(y)
        # Compare answers at the same retry cap even when the deadline falls elsewhere.
        j = min(len(raw.rows)-1,2)
        _,g,w,_ = raw.rows[j]
        out["cap16"] = dict(correct=(g==y).sum(1).tolist(),work=w.tolist())
        return out
    n = (raw.pop("grids")==y[:,None]).sum(2)
    raw.update(prefix=n[:,0].tolist(),first=n[:,1].tolist(),correct=n[:,2].tolist())
    return raw


@torch.inference_mode()
def main():
    args = arguments()
    model,base = setup(args)
    assert model.config.halt_max_steps==16 and not model.model.training
    assert sha256(args.config)=="811e64a1fa2e923e601791339b736bb3bab8bd350778ba116908d7965c021777"
    cohort = json.loads((HERE/"cohort.json").read_text())
    assert sha256(args.fresh)==cohort["held_sha"]
    with np.load(args.fresh,allow_pickle=False) as io:
        ids = io["ids"].tolist()
        assert ids==cohort["ids"] and len(set(ids))==4096
        assert not set(ids)&set(base["train_ids"].tolist()+base["cal_ids"].tolist())
        sl = slice(args.mode*1024,(args.mode+1)*1024)
        ids,x,y = ids[sl],io["x"][sl],io["y"][sl]
    meta = dict(shard=args.mode,ids=ids,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
         sources={k:sha256(HERE/k) for k in SOURCES},pools=[],
         checkpoint=sha256(args.weights),config=sha256(args.config),fresh=sha256(args.fresh))
    start = perf_counter()
    warm = base["cal_x"][:N]
    meta["checks"] = validate(model,warm)
    for arm in ARMS:
        if "-" not in arm or arm.endswith("-0"):
            one(model,warm,arm,1000+args.mode,True)
    print("checks and warm-up",meta["checks"],round(perf_counter()-start,1),flush=True)
    for i in range(0,len(ids),N):
        index = args.mode*16+i//N
        order = np.random.default_rng(81591+index).permutation(ARMS)
        obs = {}
        for arm in order:
            raw = one(model,x[i:i+N],arm,index)
            obs[arm] = score(raw,y[i:i+N])
            del raw
        meta["pools"].append(dict(index=index,runs=obs))
        print("pool",index,"seconds",round(perf_counter()-start,2),flush=True)
    meta.update(peak_cuda=torch.cuda.max_memory_allocated(),seconds=perf_counter()-start)
    file = args.out/"stress.json.gz"
    file.write_bytes(gzip.compress(json.dumps(meta,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    print("verified",args.mode,sha256(file),flush=True)


if __name__=="__main__":
    main()
