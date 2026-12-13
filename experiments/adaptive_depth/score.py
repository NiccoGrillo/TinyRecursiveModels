"""Frozen fixed-width and deployment comparisons on disjoint 64-parent pools."""
import gzip
import json
from time import perf_counter

import numpy as np
import torch

from experiments.anchor_revision.trm_data import setup, batch_for
from experiments.decision_stability.model import sha256
from .fit import estimates, restore
from .live import measure
from .roll import HERE,N,DEPTHS,extract,metadata,parse,prefix,trial,trial_input,probability
from .schedule import ARMS,evaluate


@torch.no_grad()
def check(model,x):
    """Independent no-edit fixture at each decision depth, at the same physical width."""
    b,_,_,s,p,_,_,_ = prefix(model,x)
    overlap = []
    for _ in DEPTHS:
        digits = [trial_input(b["inputs"],p,k) for k in (0,1,3,4)]
        overlap.append(sum(int((digits[i]==digits[j]).all(1).sum()) for i in (0,1) for j in (2,3)))
        null,z = trial(model,s,b,p,-1)
        s,_ = model.step(s,b)
        s,pred = model.step(s,b)
        assert torch.equal(z,pred) and torch.equal(s.z_H,null.z_H) and torch.equal(s.z_L,null.z_L)
        s,_ = model.step(s,b)
        s,z = model.step(s,b)
        p = probability(z)
    return overlap


@torch.inference_mode()
def native(model,x,count,warm,y,checks):
    """Actual eval wrapper. Include input dispatch and output transfer in timings."""
    def solve(part):
        b = batch_for(part,"cuda")
        with torch.device("cuda"):
            carry = model.model.initial_carry(b)
        for _ in range(count):
            carry,out = model.model(carry,b)
        return out["logits"].argmax(-1).cpu().numpy(),carry.halted

    solve(warm)
    times,answers = [],[]
    for i in range(0,len(x),N):
        torch.cuda.synchronize()
        then = perf_counter()
        grid,halted = solve(x[i:i+N])
        torch.cuda.synchronize()
        times.append(1000*(perf_counter()-then))
        assert bool(halted.all())==(count==model.config.halt_max_steps)
        answers.extend((grid==y[i:i+N]).sum(1).tolist())
    assert np.array_equal(answers,checks[:,count-6])
    return dict(correct=answers,ms=times)


def main():
    args = parse()
    shard = int(args.mode)
    assert 0<=shard<4
    model,base = setup(args)
    meta,models = restore(args.fit)
    assert all(meta["data"][k]==v for k,v in metadata(args).items())
    manifest = json.loads((HERE/"cohort.json").read_text())
    with np.load(args.fresh,allow_pickle=False) as io:
        ids = io["ids"].tolist()
        assert ids==manifest["ids"]
        assert len(set(ids+base["train_ids"].tolist()+base["cal_ids"].tolist()))==12288+4096+256
        part = slice(shard*3072,shard*3072+3072)
        x,y,ids = io["x"][part],io["y"][part],ids[part]
    result = dict(shard=shard,ids=ids,fit=sha256(args.fit/"fit.json"),sources={f:sha256(HERE/f)
         for f in ("PROTOCOL.md","CONTROLS.md","EXPECTATIONS.md","schedule.py","fit.py","roll.py","score.py","live.py","run.slurm")},
         device=torch.cuda.get_device_name(),torch=str(torch.__version__),
         columns=["correct","work","depth","probe_bits","winner"],fixed={},overlap_check={})
    for width in (64,32):
        then = perf_counter()
        result["overlap_check"][width] = check(model,base["cal_x"][:width])
        data = extract(model,x,y,width,True)
        values = estimates(data["features"],meta,models)
        fixed = {tickets:{arm:evaluate(data,values,arm,tickets).tolist() for arm in ARMS}
                 for tickets in ((32,48,64) if width==64 else (48,))}
        result["fixed"][width] = dict(tables=fixed,exit=data["exit"].tolist(),
                    first=data["counts"][:,0].tolist(),
                    first_exact=np.where((data["counts"]==81).any(1),
                        (data["counts"]==81).argmax(1)+6,-1).tolist(),
                    at30=data["counts"][:,-1].tolist(),
                    first_pair=data["pcounts"][:,0,:2].tolist(),
                    seconds=perf_counter()-then)
        print("width",width,result["fixed"][width]["seconds"])
        if width==64:
            assert model.config.halt_max_steps==16 and not model.model.training
            result["native"] = {count:native(model,x,count,base["cal_x"][:N],y,data["counts"])
                                for count in (9,16)}
    then = perf_counter()
    result["live"],result["ms"],result["calls"] = measure(model,models,x,y,base["cal_x"][:N])
    result.update(live_seconds=perf_counter()-then,peak_cuda=torch.cuda.max_memory_allocated())
    buf = json.dumps(result,allow_nan=False,separators=(",",":")).encode()
    file = args.out/"outcomes.json.gz"
    file.write_bytes(gzip.compress(buf,mtime=0))
    print("verified",shard,sha256(file),result["live_seconds"])


if __name__=="__main__":
    main()
