"""Independent test of aligned and crossed trajectories at two post-fork batch shapes."""
import json
from time import perf_counter

import numpy as np
import torch

from experiments.anchor_revision.trm_data import setup
from experiments.continuation_value.roll import active_prefix,alternatives,best,fork,history,prefix,view
from experiments.decision_stability.model import State,sha256
from .bank import options,atomic,HERE
from .train import evaluate,SEEDS
from .model import WorkspaceWrite


def score(model,writers,d):
    values = {}
    for key,net in writers.items():
        modes = ["aligned","cross"] if key.startswith("bound") else ["aligned"]
        if key=="bound-17":
            modes.append("zero")
        for mode in modes:
            k = key if mode=="aligned" else f"{mode}-{key.split('-')[1]}"
            values[k] = [row[0] for row in evaluate(model,net,d,mode)["rows"]]
    return values


def serial(model,state,x,conf6,pred6):
    c,g = history(model,state,x,"cuda",12)
    return best(torch.cat((conf6[:,None],c),1),torch.cat((pred6[:,None],g),1))[1]


@torch.no_grad()
def main():
    args = options()
    block = int(args.arm)
    assert 0<=block<4
    model,base = setup(args)
    file = args.fresh.with_name("confirm.npz")
    manifest = json.loads((HERE/"confirmation.json").read_text())
    assert sha256(file)==manifest["held_sha"]
    with np.load(file,allow_pickle=False) as io:
        ids = io["ids"].tolist()
        assert ids==manifest["ids"]
        assert len(set(ids+base["train_ids"].tolist()+base["cal_ids"].tolist()))==4096+4096+256
        part = slice(1024*block,1024*(block+1))
        x,y,ids = io["x"][part],io["y"][part],ids[part]
    nets,checkpoints = {},{}
    for job,arm in (("9343601","bound"),("9343604","unordered")):
        path = args.bank.parent/job
        report = json.loads((path/"result.json").read_text())
        assert all(sha256(HERE/f)==v for f,v in report["sources"].items())
        for s in SEEDS:
            key = f"{arm}-{s}"
            net = WorkspaceWrite(model.config.hidden_size,arm).cuda()
            weights = path/f"seed-{s}.pt"
            checkpoints[key] = sha256(weights)
            assert checkpoints[key]==json.loads((path/f"seed-{s}.json").read_text())["checkpoint"]
            net.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True))
            nets[key] = net
    start = perf_counter()
    rows,bank = [],[]
    for off in range(0,len(ids),32):
        i = slice(off,off+32)
        bx = x[i]
        st,z6,p4,p6,ready = prefix(model,bx,"cuda")
        _,c6,g6 = view(z6,bx)
        ax,s6,a4,a6 = active_prefix(model,bx,st,p4,p6,ready,"cuda")
        n = len(ax)
        labels = torch.tensor(y[i])
        group = [dict(id=uid,early=bool(q),six=int((g==truth).sum()))
                 for uid,q,g,truth in zip(ids[i],ready,g6,labels)]
        rows.extend(group)
        if not n:
            continue
        ay = labels[~ready]
        s8,features,c8,y8 = fork(model,ax,s6,a4,a6,"cuda")
        d = dict(x=torch.as_tensor(ax,device="cuda").long(),y=ay.cuda().long(),
                 h=s8.z_H.unflatten(0,(n,3)),l=s8.z_L.unflatten(0,(n,3)),past_h=s6.z_H,past_l=s6.z_L,
                 c8=c8.cuda(),y8=y8.cuda())
        bank.append(d)
        live = score(model,nets,d)
        ser = serial(model,s6,ax,c6[~ready],g6[~ready])
        full = serial(model,st,bx,c6,g6)[~ready]
        _,parallel = alternatives(model,ax,s8,c8,y8,"cuda",length=2)
        conf,grids = [],[]
        for lane in range(3):
            c,g = history(model,State(d["h"][:,lane],d["l"][:,lane]),ax,"cuda",2)
            conf.append(c)
            grids.append(g)
        c = torch.stack(conf,2).reshape(n,6)
        g = torch.stack(grids,2).reshape(n,6,81)
        _,equal = best(torch.cat((c8,c),1),torch.cat((y8,g),1))
        active = [r for r in group if not r["early"]]
        for j,r in enumerate(active):
            r.update(live={k:v[j] for k,v in live.items()},any8=bool((y8[j]==ay[j]).all(-1).any()),
                     serial=int((ser[j]==ay[j]).sum()),full=int((full[j]==ay[j]).sum()),
                     parallel=int((parallel[j]==ay[j]).sum()),equal=int((equal[j]==ay[j]).sum()))
        if off%256==0:
            print(block,off,round(perf_counter()-start,1),flush=True)
    regrouped = score(model,nets,{k:torch.cat([d[k] for d in bank]) for k in bank[0]})
    for j,r in enumerate(row for row in rows if not row["early"]):
        r["regrouped"] = {k:v[j] for k,v in regrouped.items()}
    result = dict(rows=rows,block=block,seconds=perf_counter()-start,device=torch.cuda.get_device_name(),
                  torch=str(torch.__version__),peak_cuda=torch.cuda.max_memory_allocated(),checkpoints=checkpoints,
                  sources={f:sha256(HERE/f) for f in ("confirm.py","CONFIRMATION.md","confirmation.json","confirm.slurm")})
    atomic(args.out/"confirmed.json",result)
    print("complete",block,len(rows),result["seconds"])


if __name__=="__main__":
    main()
