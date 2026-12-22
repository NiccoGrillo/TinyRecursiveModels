"""GH200 preflight on an audited training prefix. No optimizer, score or weights."""
import json
from pathlib import Path
import sys
import torch

import c6_train as fit
from c6_train import c3, digest, require, roll, save_json, train


def check(data, mine, expected, run):
    fit.start(run,fit.SEED)
    c3.verify()
    cfg=json.loads((mine/"config.json").read_text())
    require(cfg["manifest_sha"]==expected==digest(mine/"cases/manifest.json")
            and cfg["shard"]==0 and cfg["code"]==digest(mine/"code.txt"),"wrong prefix")
    entries=json.loads((mine/"progress.json").read_text())["files"][:4]
    require(len(entries)==4,"not enough complete blocks")
    parts=[]
    for i,e in enumerate(entries):
        name=f"block-{1024*i}.pt"
        path=mine/"chunks"/name
        require(e["file"]==name and digest(path)==e["sha256"],"changed training block")
        parts.append(torch.load(path,weights_only=True,map_location="cpu"))
    bank={k: torch.cat([d[k] for d in parts]).cuda() for k in parts[0]}
    _,ids,draw=next(train.plan(bank))
    fixed=train.sample(bank,ids)
    require(fixed["miss"].sum()==6,"wrong sampling")
    results={}
    for arm in train.ARMS:
        base=fit.released(data).eval().requires_grad_(False)
        c3.prime(base)
        ctx=roll.prefix(base,fixed["x"],529900000)
        native=roll.suffix(base,ctx,None)
        net,head=fit.components(base)
        initial=fit.init_digest(net)
        checks=fit.audit(base,net,head,fixed,ctx,native,arm)
        loss,stats,counts=fit.one(base,net,arm,fixed,draw)
        require(counts["misses"]==6 and counts["covered"]==2 and torch.isfinite(loss),
                "bad loss or batch composition")
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        require(grad>0 and initial==fit.init_digest(net),"no loss gradient or unexpected update")
        results[arm]=dict(initial=initial, parameters=sum(p.numel() for p in net.parameters()),
                          checks=checks, finite_loss=True, backward=True)
        print("checked",arm,checks["gain"],checks["projected"],checks["gated"],flush=True)
        del loss,net,head,ctx,native,base
    require(len({(v["initial"],v["checks"]["gain"]) for v in results.values()})==1,
            "unmatched initialization")
    save_json(run/"done.json",dict(job=run.name,code=digest(run/"code.txt"),mine=mine.name,
              manifest_sha=expected,checks=results,optimizer_steps=0,
              peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    data,mine,expected,run=sys.argv[1:]
    check(Path(data),Path(mine),expected,Path(run))
