"""Matched end-to-end fits of the four-step residual module, all on Isambard."""
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
import torch.nn.functional as F

from experiments.adaptive_depth.roll import atomic
from experiments.decision_stability.model import sha256
from experiments.recurrent_repair.proposals import propose
from experiments.recurrent_repair.train import learning_rate, signature, BATCH
from .common import BASE, args, sources, records, B
from .model import Consequence, ARMS, PUBLIC, features, weights, objective

SEEDS = (101,151,211)
FILES = ("DESIGN.md","model.py","train.py","evidence/bank-cluster.json")


def jobs(mode):
    # Every job has exactly two arms for each of the same three seeds.
    pairs = [(k,s) for i,s in enumerate(SEEDS) for j,k in enumerate(ARMS) if (j+i)%5==mode]
    order = np.random.default_rng(20261+mode).permutation(len(pairs))
    return [pairs[i] for i in order]


def maps():
    old = Path(os.environ["PH_OLD"])/"9545346"
    ledger = json.loads((Path(__file__).parents[1]/"recurrent_repair"/"evidence"/"train-cluster.json").read_text())
    assert sha256(old/"train.json")==ledger["hashes"]["train-0.json"]
    meta = json.loads((old/"train.json").read_text())
    path = old/"parent.pt"
    assert sha256(path)==meta["models"]["parent"]["sha"]
    table = torch.load(path,weights_only=True,map_location="cpu")["maps"]
    assert signature(table.numpy())==meta["maps"]
    return table


def load(root,key):
    assert key in ("train","cal")
    chunks = []
    for folder,item in records(root,"bank",4):
        assert item["sources"]==sources()
        path = folder/(key+".npz")
        spec = item["parts"][key]
        assert sha256(path)==spec["sha"]
        with np.load(path,allow_pickle=False) as io:
            data = {k:io[k] for k in (*PUBLIC,"y","index")}
        assert len(data["x"])==spec["rows"]
        chunks.append(data)
    cpu = {k:np.concatenate([d[k] for d in chunks]) for k in chunks[0]}
    idx = cpu.pop("index")
    assert (np.diff(idx)>0).all()
    target = torch.as_tensor(cpu.pop("y"),device="cuda",dtype=torch.long)-2
    inputs = {k:torch.as_tensor(v,device="cuda") for k,v in cpu.items()}
    return inputs,target,signature(idx)


def bits(n,seed,device):
    return torch.as_tensor(np.random.default_rng(seed).integers(0,2,n,dtype=np.int8),
                           device=device,dtype=torch.bool)


def prepare(data,arm,training):
    d,y,_ = data
    x = d["x"]
    if arm=="unbound" and training:
        a = features(d,"paired")
        b = features(d,"crossed")
    else:
        a = features(d,arm,bits(len(x),18184,x.device) if arm=="unbound" else None)
        b = None
    return a,b,d["z"],y,weights(x,d["edit"])


def metrics(d,y,logits):
    x = d["x"]
    blanks = x==1
    marks = d["edit"][:,0]!=x
    pivot = d["edit"][:,0]!=d["edit"][:,1]
    per = F.cross_entropy(logits.transpose(1,2),y,reduction="none")
    def ce(mask):
        return float(per[mask].mean())
    out = logits.argmax(-1)
    return dict(ce=ce(blanks),given_ce=ce(marks),pivot_ce=ce(pivot),other_ce=ce(blanks&~marks),
                correct=int(((out==y)&blanks).sum()),solves=int(((out==y)|~blanks).all(1).sum()))


@torch.no_grad()
def validate(net,valid,d,late):
    net.eval()
    a,_,z,y,_ = valid
    out = torch.cat([net(group,base,late)[0][:,-1]
                     for group,base in zip(a.split(BATCH),z.split(BATCH),strict=True)])
    old = propose(d["x"],d["h"][:,2],z.softmax(-1),"shift-4")
    new = propose(d["x"],d["h"][:,2],out.softmax(-1),"shift-4")
    changed = (new!=old).flatten(1).any(1)
    return dict(**metrics(d,y,out),changed=int(changed.sum()))


@torch.no_grad()
def check(net,cal,arm):
    net.eval()
    d = {k:v[:32] for k,v in cal.items()}
    late = arm=="late"
    x = features(d,arm,bits(len(d["x"]),134,d["x"].device))
    z = d["z"]
    h,p = net(x,z,late)
    assert torch.isfinite(h).all()
    a,b = net(x.flip(1),z,late)
    assert torch.equal(h,a) and torch.equal(p.flip(2),b)
    perm = torch.tensor([2,4,0,8,7,5,6,3,1],device=x.device)
    m,n = net(x.index_select(2,perm),z.index_select(2,perm),late)
    discrepancy = float(torch.maximum((m-h.index_select(-1,perm)).abs().amax(),
                                      (n-p.index_select(-1,perm)).abs().amax()))
    assert discrepancy<.01
    alt = x.clone()
    alt[:,1] = alt[:,1].roll(1,0)
    effect = float((net(alt,z,late)[1][:,:,0]-p[:,:,0]).abs().max())
    assert (effect==0)==late
    hidden = dict(first=(1,),second=(0,),guesses=(0,1),proxy=(0,1)).get(arm,())
    if hidden:
        poison = d["r"].clone()
        poison[:,list(hidden)] = torch.nan
        hidden_x = features(dict(d,r=poison),arm)
        assert torch.equal(hidden_x,x) and torch.equal(net(hidden_x,z,late)[0],h)
    crossed = features(d,"crossed")
    with torch.autocast("cuda",dtype=torch.bfloat16):
        moved = float((net(x,z,False)[0]-net(x,z,True)[0]).abs().mean())
        change = float((net(features(d,"paired"),z,late)[0]-net(crossed,z,late)[0]).abs().mean())
    assert moved>0
    return dict(swap=True,relabel=discrepancy,private=effect,masked=len(hidden),
                route_bf16=moved,crossed_bf16=change)


def fit(a,train,cal,table,arm,seed):
    tic = perf_counter()
    torch.manual_seed(seed)
    tx,flipped,z,y,weight = prepare(train,arm,True)
    valid = prepare(cal,arm,False)
    n = len(tx)
    late = arm=="late"
    net = Consequence(table).cuda()
    initial = {k:v.detach().clone() for k,v in net.named_parameters()}
    identity = hashlib.sha256(b"".join(v.cpu().numpy().tobytes() for v in initial.values())).hexdigest()
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.02,fused=True)
    total = math.ceil(n/BATCH)
    base = validate(net,valid,cal[0],late)
    gen = torch.Generator(device="cuda").manual_seed(seed+920)
    trace = []
    best = float("inf")
    name = f"{arm}-{seed}"
    path = a.out/(name+".pt")
    order_hash = hashlib.sha256()
    for epoch in range(1,25):
        net.train()
        order = torch.randperm(n,device="cuda",generator=gen)
        order_hash.update(order.cpu().numpy().astype("<i8").tobytes())
        flip = bits(n,seed*1000+epoch,tx.device) if flipped is not None else None
        loss_sum = torch.zeros((),device="cuda")
        for t,idx in enumerate(order.split(BATCH)):
            opt.param_groups[0]["lr"] = learning_rate(epoch,(t+1)/total)
            opt.zero_grad(set_to_none=True)
            data = tx.index_select(0,idx)
            if flip is not None:
                data = torch.where(flip[idx,None,None,None,None],flipped.index_select(0,idx),data)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                pred = net(data,z[idx],late)
            loss = objective(pred,y[idx],weight[idx])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            if epoch==1 and t==0:
                keys = ("stem.0.weight","value.weight","feedback","update.0.weight",
                        "update.2.weight","digit.weight","fuse.0.weight","fuse.2.weight")
                grads = {k:float(v.grad.norm()) for k,v in net.named_parameters() if k in keys}
                grads["message"] = float(net.update[0].weight.grad[:,-len(net.feedback):].norm())
                assert len(grads)==len(keys)+1 and min(grads.values())>0 and torch.isfinite(norm)
            opt.step()
            loss_sum += loss.detach()*len(idx)
        row = dict(epoch=epoch,loss=float(loss_sum)/n,order=order_hash.hexdigest(),
                   **validate(net,valid,cal[0],late))
        assert np.isfinite(row["loss"]) and np.isfinite(row["ce"])
        trace.append(row)
        if row["ce"]<best:
            best,selected = row["ce"],epoch
            torch.save(net.state_dict(),path)
        if epoch==1 or epoch%6==0:
            print(name,epoch,round(row["ce"],6),row["changed"],round(perf_counter()-tic,1),flush=True)
    net.load_state_dict(torch.load(path,weights_only=True,map_location="cuda"))
    changes = {k:float((v.detach().bfloat16().float()-initial[k].bfloat16().float()).norm())
               for k,v in net.named_parameters() if k in grads}
    changes["message"] = float((net.update[0].weight.detach().bfloat16().float()-
                     initial["update.0.weight"].bfloat16().float())[:,-len(net.feedback):].norm())
    assert min(changes.values())>0
    sanity = check(net,cal[0],arm)
    assert abs(validate(net,valid,cal[0],late)["ce"]-best)<1.e-6
    assert torch.equal(net.maps.cpu(),table)
    torch.cuda.synchronize()
    return dict(n=n,cal=len(valid[0]),params=sum(p.numel() for p in net.parameters()),initial_hash=identity,
                selected=selected,steps=total*len(trace),sha=sha256(path),grad=grads,cast_change=changes,
                check=sanity,initial=base,curve=trace,seconds=perf_counter()-tic)


def main():
    a = args()
    start = perf_counter()
    train,cal = [load(a.out.parent,key) for key in ("train","cal")]
    table = maps()
    report = dict(base_revision=BASE,mode=a.mode,models={},sources=sources(FILES),
                  maps=signature(table.numpy()),indices=[train[2],cal[2]],
                  device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  frozen=metrics(cal[0],cal[1],cal[0]["z"]))
    for arm,seed in jobs(a.mode):
        report["models"][f"{arm}-{seed}"] = fit(a,train,cal,table,arm,seed)
        report.update(seconds=perf_counter()-start,peak_cuda=torch.cuda.max_memory_allocated())
        atomic(a.out/"train.json",report)
    print("verified",sha256(a.out/"train.json"),flush=True)


if __name__=="__main__":
    main()
