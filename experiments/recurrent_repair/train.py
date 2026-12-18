"""Matched new fits. Training and validation require a CUDA allocation."""
import hashlib
import json
import math
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from experiments.adaptive_depth.replicate import arguments
from experiments.adaptive_depth.roll import atomic
from experiments.decision_stability.model import sha256
from experiments.symbol_pairing.affinity import affinity
from .bank import HERE, flags, sources
from .model import ARMS, SEEDS, Repair, link, objective, observations

BATCH = 128
TRAIN_FILES = ("LEARNING.md","model.py","train.py","../symbol_pairing/affinity.py",
               "evidence/bank-cluster.json")


def signature(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def read_banks(root,key):
    assert key in ("train","cal")
    ledger = json.loads((HERE/"evidence/bank-cluster.json").read_text())
    spec = json.loads((HERE/"cohort.json").read_text())
    size = spec["sizes"][key]//4
    chunks = []
    for i,(job,name) in enumerate(ledger["raw"].items()):
        path = root/job
        assert sha256(path)==ledger["hashes"][name]
        meta = json.loads(path.read_text())
        assert meta["mode"]==i and meta["sources"]==sources()
        f = path.parent/(key+".npz")
        info = meta["parts"][key]
        assert sha256(f)==info["sha"]
        with np.load(f,allow_pickle=False) as io:
            data = dict(io)
        idx = data["index"]
        assert len(idx)==info["rows"] and i*size<=idx.min()<=idx.max()<(i+1)*size
        chunks.append(data)
    assert len(chunks)==4
    out = {k:np.concatenate([q[k] for q in chunks]) for k in chunks[0]}
    assert (np.diff(out["index"])>0).all()
    return out


def tensors(data):
    return tuple(torch.as_tensor(data[k],device="cuda") for k in ("x","hist","y"))


def dataset(data,arm):
    x,hist,y = data
    return observations(x,hist,arm),y.long()-2,x==1


def learning_rate(epoch,fraction):
    t = epoch-1+fraction
    if t<1:
        return .002*t
    if epoch<=16:
        return .0003+.00085*(1+math.cos(math.pi*(t-1)/15))
    return .00005+.000125*(1+math.cos(math.pi*(t-16)/8))


def longer(curve):
    assert len(curve)==16
    return sum(v["ce"] for v in curve[12:16])<=.99*sum(v["ce"] for v in curve[8:12])


@torch.no_grad()
def validate(net,valid,kind,failed,rescue):
    net.eval()
    x,y,blank = valid
    z = torch.cat([net(piece,kind)[0] for piece in x.split(BATCH)])
    loss = F.cross_entropy(z[:,-1].transpose(1,2),y,reduction="none")
    right = (z.argmax(-1).eq(y[:,None])|~blank[:,None]).all(2)
    return dict(ce=float(loss[blank].mean()),solves=right.sum(0).tolist(),
                hard=right[failed].sum(0).tolist(),rescue=int(right[rescue,-1].sum()))


@torch.no_grad()
def check(net,data,kind):
    net.eval()
    x = data[0][:32]
    order = torch.tensor([4,8,2,6,0,1,7,3,5],device=x.device)
    y,z = net(x,kind)
    yr,zr = net(x.index_select(2,order),kind)
    yf,zf = net(x.flip(1),kind)
    assert torch.equal(y,yf) and torch.equal(z.flip(2),zf)
    residual = float(torch.maximum((y.index_select(-1,order)-yr).abs().max(),
                                   (z.index_select(-1,order)-zr).abs().max()))
    assert residual<.01 and torch.isfinite(y).all(), residual
    alt = x.clone()
    alt[:,1] = alt[:,1].roll(1,0)
    _,a = net(alt,kind)
    effect = float((z[:,:,0]-a[:,:,0]).abs().max())
    if kind=="independent":
        assert effect==0
    else:
        assert effect>0
    with torch.autocast("cuda",dtype=torch.bfloat16):
        live = net(x,"exchange")[0]
        frozen = net(x,"static")[0]
    movement = float((live-frozen).abs().mean())
    assert movement>0 and torch.isfinite(live).all()
    return dict(relabel=residual,lane_swap_exact=True,private_response=effect,bf16_route=movement)


def fit(a,train,cal,mask,maps,seed,arm):
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    start = perf_counter()
    tx = dataset(train,arm)
    valid = dataset(cal,arm)
    kind = link(arm)
    n = len(tx[0])
    net = Repair(maps).cuda()
    optimizer = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.02,fused=True)
    total = math.ceil(n/BATCH)
    baseline = validate(net,valid,kind,*mask)
    initial = {k:v.detach().clone() for k,v in net.named_parameters()}
    gen = torch.Generator(device="cuda").manual_seed(seed+920)
    trace = []
    best = float("inf")
    path = a.out/(arm+".pt")
    order_hash = hashlib.sha256()
    for epoch in range(1,25):
        net.train()
        order = torch.randperm(n,device="cuda",generator=gen)
        order_hash.update(order.cpu().numpy().astype("<i8").tobytes())
        epoch_loss = torch.zeros((),device="cuda")
        for t,idx in enumerate(order.split(BATCH)):
            optimizer.param_groups[0]["lr"] = learning_rate(epoch,(t+1)/total)
            optimizer.zero_grad(set_to_none=True)
            data,y,blank = (v.index_select(0,idx) for v in tx)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                pred = net(data,kind)
            loss = objective(pred,y,blank)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            if epoch==1 and t==0:
                keys = ("stem.0.weight","value.weight","feedback","update.0.weight",
                        "update.2.weight","digit.weight","fuse.0.weight")
                grads = {k:float(v.grad.norm()) for k,v in net.named_parameters() if k in keys}
                grads["message"] = float(net.update[0].weight.grad[:,-len(net.feedback):].norm())
                assert len(grads)==len(keys)+1 and min(grads.values())>0 and torch.isfinite(norm)
            optimizer.step()
            epoch_loss += loss.detach()*len(idx)
        row = dict(epoch=epoch,loss=float(epoch_loss)/n,order=order_hash.hexdigest(),
                   **validate(net,valid,kind,*mask))
        assert np.isfinite(row["loss"]) and np.isfinite(row["ce"])
        trace.append(row)
        if row["ce"]<best:
            best,selected = row["ce"],epoch
            torch.save(net.state_dict(),path)
        if epoch==1 or epoch%4==0:
            print(arm,epoch,"ce",round(row["ce"],6),"solved",row["solves"],
                  "seconds",round(perf_counter()-start,1),flush=True)
        if epoch==16 and not longer(trace):
            break
    net.load_state_dict(torch.load(path,weights_only=True,map_location="cuda"))
    changes = {k:float((v.detach().bfloat16().float()-initial[k].bfloat16().float()).norm())
               for k,v in net.named_parameters() if k in grads}
    changes["message"] = float((net.update[0].weight.detach().bfloat16().float()-
                     initial["update.0.weight"].bfloat16().float())[:,-len(net.feedback):].norm())
    assert min(changes.values())>0
    sanity = check(net,valid,kind)
    assert abs(validate(net,valid,kind,*mask)["ce"]-best)<1.e-6
    assert torch.equal(net.maps,torch.as_tensor(maps,device="cuda"))
    torch.cuda.synchronize()
    return dict(n=n,cal=len(valid[0]),params=sum(p.numel() for p in net.parameters()),
                selected=selected,steps=total*len(trace),sha=sha256(path),grad=grads,cast_change=changes,
                check=sanity,initial=baseline,curve=trace,seconds=perf_counter()-start)


def main():
    a = arguments()
    start = perf_counter()
    seed = SEEDS[a.mode]
    train = read_banks(a.out.parent,"train")
    cal = read_banks(a.out.parent,"cal")
    freq,maps = affinity(train["y"]-2)
    failed,novel = flags(cal)
    rescue = cal["confidence"]<.98
    mask = tuple(torch.as_tensor(v,device="cuda") for v in (failed,rescue))
    report = dict(seed=seed,models={},sources=sources(TRAIN_FILES),frequency=signature(freq),
                  maps=signature(maps),indices=signature(train["index"]),
                  device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  cal=dict(rows=len(failed),hard=int(failed.sum()),novel=int(novel.sum()),
                           rescue=int(rescue.sum()),stay=int((cal["final"]==cal["y"]).all(1)[rescue].sum())))
    tr,va = tensors(train),tensors(cal)
    for arm in np.random.default_rng(seed+65).permutation(ARMS).tolist():
        report["models"][arm] = fit(a,tr,va,mask,maps,seed,arm)
        report.update(seconds=perf_counter()-start,peak_cuda=torch.cuda.max_memory_allocated())
        atomic(a.out/"train.json",report)
        print("selected",arm,report["models"][arm]["selected"],flush=True)


if __name__=="__main__":
    main()
