"""Evaluate the complete first-decision table. No solution enters the executor."""
from pathlib import Path
import gzip
import json
from time import perf_counter
import numpy as np
import torch

from experiments.adaptive_depth.replicate import arguments
from experiments.adaptive_depth.roll import prefix,observe
from experiments.clocked_trials.study import validate
from experiments.clocked_trials.trial import shortlist
from experiments.anchor_revision.trm_data import setup
from experiments.decision_stability.model import sha256

HERE = Path(__file__).parent
FILES = ("cohort.py","cohort.json","ids.json.gz","audit.py","run.slurm","PROTOCOL.md")
B = 64
BASE = 6


def data(path,part):
    meta = json.loads((HERE/"cohort.json").read_text())
    assert sha256(HERE/"ids.json.gz")==meta["all_ids"]
    assert sha256(path)==meta["parts"][part]["sha"]
    expected = json.loads(gzip.decompress((HERE/"ids.json.gz").read_bytes()))[part]
    with np.load(path,allow_pickle=False) as io:
        ids = io["ids"].tolist()
        assert ids==expected and len(ids)==len(set(ids))==meta["parts"][part]["n"]
        return ids,io["x"],io["y"]


def run(model,x,check):
    b,_,_,s,p,c,g,stop = prefix(model,x)
    inp = b["inputs"]
    idx = torch.arange(len(x),device=p.device)
    sites,order = shortlist(inp,p)
    site = sites[:,0]
    digits = order[idx,site]+2
    grids,confidence = [g],[c]
    # [6,7,8,9,10,16] followed by the nine releases, then nine held edits.
    state = s
    for t in range(7,17):
        state,z = model.step(state,b)
        if t in (7,8,9,10,16):
            _,v,h = observe(z,inp)
            confidence.append(v)
            grids.append(h)
        if t==8:
            repeat = s
            for _ in range(2):
                repeat,z2 = model.step(repeat,b)
            assert all(torch.equal(u,v) for u,v in
                       ((repeat.z_H,state.z_H),(repeat.z_L,state.z_L),(z,z2)))
    held = []
    for rank in range(9):
        temp = inp.clone()
        temp[idx,site] = digits[:,rank].to(inp.dtype)
        if check:
            assert ((temp!=inp).sum(1)==1).all() and (inp[idx,site]==1).all()
        alternate = dict(b,inputs=temp)
        mid,_ = model.step(s,alternate)
        _,z = model.step(mid,b)
        _,v,h = observe(z,inp)
        grids.append(h)
        confidence.append(v)
        _,z = model.step(mid,alternate)
        _,v,h = observe(z,inp)
        held.append((v,h))
    return (inp,site,digits,stop,torch.stack(grids+[h for _,h in held],1),
            torch.stack(confidence+[v for v,_ in held],1))


def diagnostics(out,y):
    # All board relations, rank of the truth and cell agreement are audit-only.
    inp,site,digits,stop,grid,confidence = out
    truth = torch.as_tensor(y,device=inp.device)
    ix = torch.arange(len(inp),device=inp.device)
    k = torch.arange(81,device=inp.device)[None]
    u = site[:,None]
    peers = (k//9==u//9)|(k%9==u%9)|((k//27==u//27)&(k%9//3==u%9//3))
    legal = ~((inp[:,None,:]==digits[:,:,None])&peers[:,None,:]).any(2)
    hit = digits==truth[ix,site,None]
    assert (hit.sum(1)==1).all() and (legal|~hit).all()
    mask = (inp==1)&(k!=u)
    ok = grid==truth[:,None,:]
    ref = ok[:,2:3]
    change = (grid!=grid[:,2:3])&mask[:,None]
    assert torch.isfinite(confidence).all()
    values = dict(active=~stop,true_rank=hit.int().argmax(1),legal=legal,
        blanks=mask.sum(-1),distant_blanks=(mask&~peers).sum(-1),
        score=confidence,correct=ok.sum(2),other=(ok&mask[:,None]).sum(2),
        distant=(ok&(mask&~peers)[:,None]).sum(2),fixed=(ok&~ref&mask[:,None]).sum(2),
        spoiled=(~ok&ref&mask[:,None]).sum(2),changed=change.sum(2),
        pivot=ok[ix,:,site])
    return {k:z.cpu().tolist() for k,z in values.items()}


@torch.inference_mode()
def main():
    a = arguments()
    model,base = setup(a)
    assert not model.model.training and model.config.halt_max_steps==16
    assert sha256(a.config)=="811e64a1fa2e923e601791339b736bb3bab8bd350778ba116908d7965c021777"
    ids,x,y = data(a.fresh,"audit")
    assert len(ids)==8192 and not set(ids)&set(base["train_ids"].tolist()+base["cal_ids"].tolist())
    start = perf_counter()
    warm = base["cal_x"][:B]
    checks = validate(model,warm)
    run(model,warm,True)
    part = slice(2048*a.mode,2048*(a.mode+1))
    meta = dict(ids=ids[part],shard=a.mode,checkpoint=sha256(a.weights),config=sha256(a.config),
                torch=str(torch.__version__),device=torch.cuda.get_device_name(),checks=checks,
                sources={k:sha256(HERE/k) for k in FILES},pools=[],ms=[])
    print("validated",checks,flush=True)
    for i in range(part.start,part.stop,B):
        torch.cuda.synchronize()
        then = perf_counter()
        out = run(model,x[i:i+B],False)
        torch.cuda.synchronize()
        meta["ms"].append(1000*(perf_counter()-then))
        meta["pools"].append(diagnostics(out,y[i:i+B]))
        if i%B==0 and (i+B)%512==0:
            print("through",i+B,"seconds",round(perf_counter()-start,2),flush=True)
    meta.update(seconds=perf_counter()-start,peak_cuda=torch.cuda.max_memory_allocated())
    file = a.out/"audit.json.gz"
    file.write_bytes(gzip.compress(json.dumps(meta,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    print("verified",sha256(file),flush=True)


if __name__=="__main__":
    main()
