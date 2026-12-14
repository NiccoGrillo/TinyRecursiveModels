"""Run one 1,024-original shard of all registered comparisons on a GH200."""
from pathlib import Path
import gzip
import json
from time import perf_counter

import numpy as np
import torch

from experiments.anchor_revision.trm_data import batch_for,setup
from experiments.decision_stability.model import sha256
from experiments.adaptive_depth.replicate import arguments
from experiments.adaptive_depth.roll import N
from . import trial,restart
from .common import audit
from .clock import Log

HERE = Path(__file__).parent
FILES = ("clock.py","trial.py","restart.py","study.py","common.py","cohort.py",
         "PROTOCOL.md","cohort.json","run.slurm")
ARMS = ["native",*trial.WORK,*trial.TIME]+[
        f"{k}-{s}" for k in ("pooled","gar","wide") for s in (0,1,2)]


@torch.inference_mode()
def validate(model,x):
    b = batch_for(x,"cuda")
    init = model.initial(b)
    g,q,s = restart.block(model,b,init)
    g2,q2,s2 = restart.block(model,b,model.initial(b))
    assert all(torch.equal(u,v) for u,v in ((g,g2),(q,q2),(s.z_L,s2.z_L),(s.z_H,s2.z_H)))
    with torch.device("cuda"):
        carry = model.model.initial_carry(b)
    for _ in range(16):
        carry,out = model.model(carry,b)
    assert bool(carry.halted.all()) and torch.equal(g,out["logits"].argmax(-1))
    assert torch.equal(out["q_halt_logits"],q)
    draws = torch.randn((N,81,model.config.hidden_size),device="cuda")
    perturbed = restart.direction(model,b,draws)
    changed = (perturbed.z_H!=init.z_H).any(-1)
    assert torch.equal(changed[:,-81:],b["inputs"]==1) and not bool(changed[:,:-81].any())
    assert torch.equal(perturbed.z_L,init.z_L)
    ratio = perturbed.z_H[changed].float().norm(dim=-1)/model.inner.H_init.float().norm()
    gap = float((ratio-1).abs().max())
    assert gap<.005
    return dict(null=True,wrapper=True,max_norm_error=gap,changed=int(changed.sum()))


@torch.inference_mode()
def execute(model,x,arm,pool):
    log = Log()
    if arm=="native":
        b = batch_for(x,"cuda")
        with torch.device("cuda"):
            carry = model.model.initial_carry(b)
        for _ in range(16):
            carry,out = model.model(carry,b)
        log.publish(out["logits"].argmax(-1),np.full(N,16,int),16)
    elif "-" in arm:
        kind,seed = arm.split("-")
        restart.run(model,x,kind,int(seed),pool,log)
    else:
        trial.run(model,x,arm,pool,log)
    return log


def main():
    args = arguments()
    model,base = setup(args)
    assert model.config.halt_max_steps==16 and not model.model.training
    assert sha256(args.config)=="811e64a1fa2e923e601791339b736bb3bab8bd350778ba116908d7965c021777"
    pop = json.loads((HERE/"cohort.json").read_text())
    assert sha256(args.fresh)==pop["held_sha"]
    with np.load(args.fresh,allow_pickle=False) as io:
        ids = io["ids"].tolist()
        assert ids==pop["ids"] and len(set(ids))==4096
        assert not set(ids)&set(base["train_ids"].tolist()+base["cal_ids"].tolist())
        sl = slice(args.mode*1024,(args.mode+1)*1024)
        ids,x,y = ids[sl],io["x"][sl],io["y"][sl]
    meta = dict(shard=args.mode,ids=ids,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
         sources={k:sha256(HERE/k) for k in FILES},pools=[],
         checkpoint=sha256(args.weights),config=sha256(args.config),fresh=sha256(args.fresh))
    start = perf_counter()
    warm = base["cal_x"][:N]
    meta["checks"] = validate(model,warm)
    print("validated",meta["checks"],flush=True)
    for a in ARMS:
        if "-" not in a or a.endswith("-0"):
            execute(model,warm,a,1000+args.mode)
    print("warm complete",round(perf_counter()-start,1),flush=True)
    for i in range(0,len(x),N):
        index = args.mode*16+i//N
        order = np.random.default_rng(5914+index).permutation(ARMS).tolist()
        part = slice(i,i+N)
        obs = {}
        # No scoring work occurs in a timed region.
        for a in order:
            log = execute(model,x[part],a,index)
            obs[a] = log.score(y[part])
            del log
        common = audit(model,x[part],y[part])
        meta["pools"].append(dict(index=index,runs=obs,audit=common))
        print("pool",index,"seconds",round(perf_counter()-start,2),flush=True)
    meta.update(peak_cuda=torch.cuda.max_memory_allocated(),seconds=perf_counter()-start)
    file = args.out/"observations.json.gz"
    file.write_bytes(gzip.compress(json.dumps(meta,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    print("verified",args.mode,sha256(file),flush=True)


if __name__=="__main__":
    main()
