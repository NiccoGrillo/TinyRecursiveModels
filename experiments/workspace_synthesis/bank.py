"""Run once on the cluster. Save private training carries and independent controls."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.anchor_revision.trm_data import parser, setup
from experiments.continuation_value.roll import active_prefix, best, fork, history, prefix, view
from experiments.decision_stability.model import sha256

HERE = Path(__file__).parent


def options():
    p = parser()
    p.add_argument("--arm", required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--fresh", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device!="cuda" or not torch.cuda.is_available():
        raise ValueError("This campaign requires an allocated CUDA GPU on Isambard")
    assert sha256(args.config)=="811e64a1fa2e923e601791339b736bb3bab8bd350778ba116908d7965c021777"
    assert sha256(args.fresh)==json.loads((HERE/"cohort.json").read_text())["held_sha"]
    return args


def atomic(path,record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def augmentation(x,y):
    rng = np.random.default_rng(1313)
    index = np.arange(len(x))[:,None]
    yield x,y
    for _ in range(3):
        table = np.stack([np.r_[0,1,rng.permutation(np.arange(2,11))] for _ in range(len(x))])
        yield table[index,x].astype(np.uint8),table[index,y].astype(np.uint8)


def controls(model, state, x, y, state8, ax, ay, ready, c8, y8, z6):
    n = len(ax)
    c, h = history(model,state,x,"cuda",12)
    c6 = view(z6,x)[1]
    _, serial = best(torch.cat((c6[:,None],c),1),torch.cat((z6.argmax(-1).cpu()[:,None],h),1))
    conf, grids = history(model,state8,np.repeat(ax,3,0),"cuda",6)
    conf, grids = conf.view(n,3,6),grids.view(n,3,6,81)
    inc, prior = best(c8,y8)
    def score(ans):
        return (ans==ay).sum(-1)
    def resume(j):
        i = torch.arange(n)
        _,g = best(torch.cat((inc[:,None],conf[i,j]),1),torch.cat((prior[:,None],grids[i,j]),1))
        return score(g)
    _, equal = best(torch.cat((c8,conf[:,:,:2].transpose(1,2).reshape(n,6)),1),
                    torch.cat((y8,grids[:,:,:2].transpose(1,2).reshape(n,6,81)),1))
    return dict(serial=score(serial[~ready]),confidence=resume(c8.argmax(1)),
                parent=resume(0),equal=score(equal),
                any_lane=torch.cat((y8[:,:,None],grids),2).eq(ay[:,None,None]).all(-1).any(-1).any(-1))


@torch.no_grad()
def extract(args,model,x,y,ids,split):
    started = perf_counter()
    saved = {}
    six, active, original = [], [], []
    def add(k,v):
        saved.setdefault(k,[]).append(v.detach().cpu().contiguous())
    versions = augmentation(x,y) if split=="train" else [(x,y)]
    for version,(xs,ys) in enumerate(versions):
        for i in range(0,len(ids),args.batch):
            part = slice(i,i+args.batch)
            bx,by = xs[part],torch.as_tensor(ys[part]).long()
            state,z6,p4,p6,ready = prefix(model,bx,args.device)
            six.extend((z6.argmax(-1).cpu()==by).sum(1).tolist())
            active.extend((~ready).tolist())
            original.extend(ids[part])
            if ready.all():
                continue
            ax,s6,a4,a6 = active_prefix(model,bx,state,p4,p6,ready,args.device)
            ay = by[~ready]
            s8,d,c8,y8 = fork(model,ax,s6,a4,a6,args.device)
            n = len(ax)
            add("x",torch.as_tensor(ax).long())
            add("y",ay)
            add("h",s8.z_H.unflatten(0,(n,3)))
            add("l",s8.z_L.unflatten(0,(n,3)))
            add("past_h",s6.z_H)
            add("past_l",s6.z_L)
            add("c8",c8)
            add("y8",y8)
            add("any8",y8.eq(ay[:,None]).all(-1).any(-1))
            if split=="fresh":
                for k,v in controls(model,state,bx,by,s8,ax,ay,ready,c8,y8,z6).items():
                    add(k,v)
        print(split,"version",version,"cumulative active",sum(active),"seconds",round(perf_counter()-started,1))
    data = {k:torch.cat(v) for k,v in saved.items()}
    path = args.out/(split+".pt")
    assert len(data["x"])==sum(active)
    assert data["h"].dtype==torch.bfloat16 and data["l"].dtype==torch.bfloat16
    torch.save(data,path)
    meta = dict(ids=original,active=active,six=six)
    atomic(args.out/(split+"-index.json"),meta)
    return dict(sha=sha256(path),index=sha256(args.out/(split+"-index.json")),
                count=len(active),active=sum(active),bytes=path.stat().st_size,seconds=perf_counter()-started)


def main():
    args = options()
    model, base = setup(args)
    with np.load(args.fresh,allow_pickle=False) as fresh:
        ids = fresh["ids"].tolist()
        assert ids==json.loads((HERE/"cohort.json").read_text())["ids"]
        assert len(set(ids+base["train_ids"].tolist()+base["cal_ids"].tolist()))==1024+4096+256
        result = dict(protocol=sha256(HERE/"PROTOCOL.md"),source=sha256(__file__),
                      data=sha256(args.data),fresh=sha256(args.fresh),config=sha256(args.config),
                      weights=sha256(args.weights),device=torch.cuda.get_device_name(),torch=str(torch.__version__))
        for split in ("cal","train","fresh"):
            parent = fresh if split=="fresh" else base
            lead = "" if split=="fresh" else split+"_"
            result[split] = extract(args,model,parent[lead+"x"],parent[lead+"y"],parent[lead+"ids"].tolist(),split)
            print(split,result[split])
    result["peak_cuda"] = torch.cuda.max_memory_allocated()
    atomic(args.out/"bank.json",result)


if __name__=="__main__":
    main()
