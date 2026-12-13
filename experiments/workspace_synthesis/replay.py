"""Use exactly the same active batch for all post-eight recurrent continuations."""
import json
import torch
import numpy as np

from experiments.anchor_revision.trm_data import setup
from experiments.continuation_value.roll import active_prefix,best,fork,history,prefix,view
from experiments.decision_stability.model import State,sha256
from .bank import options,atomic,HERE
from .model import WorkspaceWrite
from .train import evaluate,load,SEEDS


@torch.no_grad()
def main():
    args = options()
    model,_ = setup(args)
    directory = args.bank.parent
    meta = json.loads((args.bank/"bank.json").read_text())
    cache,index = load(args,meta,"fresh")
    writers = {}
    saved,archives = {},{}
    for job in args.arm.split("-"):
        source = directory/job
        report = json.loads((source/"result.json").read_text())
        arm = report["arm"]
        assert all(sha256(HERE/f)==v for f,v in report["sources"].items())
        for seed in SEEDS:
            key = f"{arm}-{seed}"
            net = WorkspaceWrite(model.config.hidden_size,arm).cuda()
            file = source/f"seed-{seed}.pt"
            archives[key] = sha256(file)
            assert archives[key]==json.loads((source/f"seed-{seed}.json").read_text())["checkpoint"]
            net.load_state_dict(torch.load(file,map_location="cuda",weights_only=True))
            writers[key] = net
            saved[key] = report["results"][str(seed)]["aligned"]["rows"]
    ref = evaluate(model,writers["bound-17"],cache)
    cached_count_changes = sum(a[0]!=b[0] for a,b in zip(ref["rows"],saved["bound-17"]))
    with np.load(args.fresh,allow_pickle=False) as fresh:
        x,y = fresh["x"],fresh["y"]
        assert fresh["ids"].tolist()==index["ids"]
    result = dict(source=sha256(__file__),protocol=sha256(HERE/"REPLAY.md"),weights=archives,
                  cached_count_changes=cached_count_changes,device=torch.cuda.get_device_name(),
                  torch=str(torch.__version__),batch=args.batch,groups=[],mismatches={},rows=[])
    offset = 0
    for start in range(0,len(x),args.batch):
        part = slice(start,start+args.batch)
        bx = x[part]
        state,z6,p4,p6,ready = prefix(model,bx,"cuda")
        assert (~ready).tolist()==index["active"][part]
        ax,s6,a4,a6 = active_prefix(model,bx,state,p4,p6,ready,"cuda")
        n = len(ax)
        result["groups"].append(n)
        if not n:
            continue
        take = slice(offset,offset+n)
        s8,features,c8,y8 = fork(model,ax,s6,a4,a6,"cuda")
        labels = torch.tensor(y[part])[~ready]
        d = dict(x=torch.as_tensor(ax,device="cuda").long(),y=labels.cuda().long(),
                 h=s8.z_H.unflatten(0,(n,3)),l=s8.z_L.unflatten(0,(n,3)),
                 past_h=s6.z_H,past_l=s6.z_L,c8=c8.cuda(),y8=y8.cuda())
        for k,v in d.items():
            diff = (v!=cache[k][take]).flatten(1).any(1)
            result["mismatches"][k] = result["mismatches"].get(k,0)+int(diff.sum())
        def count(g):
            return (g==labels).sum(-1)
        # Match the exact active width for all three continuations and for serial.
        cs,ys = history(model,s6,ax,"cuda",12)
        _,serial = best(torch.cat((view(z6,bx)[1][~ready,None],cs),1),
                        torch.cat((z6.argmax(-1).cpu()[~ready,None],ys),1))
        conf,grids = [],[]
        for j in range(3):
            c,g = history(model,State(d["h"][:,j],d["l"][:,j]),ax,"cuda",6)
            conf.append(c)
            grids.append(g)
        c,g = torch.stack(conf,1),torch.stack(grids,1)
        all_grids = torch.cat((y8[:,:,None],g),2)
        oracle = (all_grids==labels[:,None,None]).all(-1).any(-1).any(-1)
        def retain(j):
            t = torch.arange(n)
            return best(torch.cat((c8,c[t,j]),1),torch.cat((y8,g[t,j]),1))[1]
        _,equal = best(torch.cat((c8,c[:,:,:2].transpose(1,2).reshape(n,6)),1),
                       torch.cat((y8,g[:,:,:2].transpose(1,2).reshape(n,6,81)),1))
        entries = dict(serial=count(serial),confidence=count(retain(c8.argmax(1))),
                       parent=count(retain(0)),equal=count(equal),
                       independent_oracle=oracle.long()*81,
                       available8=(y8==labels[:,None]).all(-1).any(-1).long()*81)
        for key,w in writers.items():
            seed = key.split("-")[1]
            variants = ["aligned","zero","left","right","cross"] if key.startswith("bound-") else ["aligned"]
            for mode in variants:
                k = key if mode=="aligned" else f"{mode}-{seed}"
                outcome = evaluate(model,w,d,mode)
                entries[k] = torch.tensor([r[0] for r in outcome["rows"]])
        for i in range(n):
            result["rows"].append({k:int(v[i]) for k,v in entries.items()})
        offset += n
        if start%256==0:
            print(start,offset,result["mismatches"],flush=True)
    assert offset==sum(index["active"])
    result["peak_cuda"] = torch.cuda.max_memory_allocated()
    atomic(args.out/"replay.json",result)
    print("verified",offset,result["mismatches"],cached_count_changes,flush=True)


if __name__=="__main__":
    main()
