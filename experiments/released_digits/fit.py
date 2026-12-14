"""Matched trained controls for reading two previously released trials."""
import json
import math
import os
from time import perf_counter
import numpy as np
import torch

from experiments.adaptive_depth.replicate import arguments
from experiments.decision_stability.model import sha256
from .audit import HERE
from .chooser import ARMS,KEYS,Chooser,encode,objective

SEEDS = (17,47,83)
BATCH = 256
EPOCHS = 20
FILES = ("chooser.py","bank.py","audit.py","cohort.json","DESIGN.md","LEARNING.md",
         "fit.py","fit.slurm","evaluate.py","evaluate.slurm")


def sources():
    return {k:sha256(HERE/k) for k in FILES}


def banks(root,ids,part):
    chunks = []
    offset = 0
    population = json.loads((HERE/"cohort.json").read_text())["parts"][part]
    for job in ids.split(","):
        base = root/job
        meta = json.loads((base/"bank.json").read_text())
        for k,digest in meta["sources"].items():
            assert sha256(HERE/k)==digest,k
        assert meta["checkpoint"]=="20e9dc7ebf83b9b41a8b3f58f5fd94ee3a7eb0b0d245bdeeb14e2f1488d1daaf"
        spec = meta["parts"][part]
        assert spec["source"]==population["sha"]
        assert spec["first"]==offset and sha256(base/(part+".npz"))==spec["sha"]
        with np.load(base/(part+".npz"),allow_pickle=False) as io:
            data = {k:io[k] for k in (*KEYS,"index","truth","prior","outcome","covered")}
        assert (data["index"]>=offset).all() and (data["index"]<offset+spec["n"]).all()
        offset += spec["n"]
        chunks.append(data)
    assert offset==population["n"]
    data = {k:np.concatenate([z[k] for z in chunks]) for k in chunks[0]}
    assert len(set(zip(data["index"],data["stage"])))==len(data["index"])
    if part!="train":
        assert (data["stage"]==1).all()
    return {k:torch.as_tensor(z,device="cuda") for k,z in data.items()}


def features(data,arm):
    # Batch during construction to limit peak memory.
    def part(i):
        sl = slice(i,i+1024)
        return encode({k:data[k][sl] for k in KEYS},arm,data["index"][sl])
    return torch.cat([part(i) for i in range(0,len(data["index"]),1024)])


def labels(data):
    return data["outcome"].float(),(data["symbols"]==data["truth"].long()[:,:,None]).flatten(1).float()


@torch.no_grad()
def predict(net,x):
    net.eval()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        out = [net(z) for z in x.split(BATCH)]
    return tuple(torch.cat(t) for t in zip(*out))


def policy(logits):
    return logits.sigmoid().mean(2)


def assess(output,y):
    logits = output[0]
    v = logits.sigmoid()
    centered = v-v.mean(1,keepdim=True)-(y-y.mean(1,keepdim=True))
    orient = centered[:,4::2]-centered[:,5::2]
    error = centered.square().mean()+.25*orient.square().mean()
    action = policy(logits).argmax(1)
    value = y[torch.arange(len(action),device=y.device),action]
    return dict(error=float(error),utility=float(value.mean()),exact=value.sum(0).tolist(),
                switches=int((action!=0).sum()))


def train_one(out,train,cal,seed,arm):
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    start = perf_counter()
    x,z = features(train,arm),features(cal,arm)
    y,aux = labels(train)
    target,_ = labels(cal)
    n = len(x)
    model = Chooser().cuda()
    path = out/(arm+".pt")
    opt = torch.optim.AdamW(model.parameters(),lr=3.e-4,weight_decay=.02,fused=True)
    total = math.ceil(n/BATCH)
    trace = []
    best = float("inf")
    initial = {k:p.detach().clone() for k,p in model.named_parameters()}
    gen = torch.Generator(device="cuda").manual_seed(seed+920)
    baseline = assess(predict(model,z),target)
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(n,device="cuda",generator=gen)
        net_loss = torch.zeros((),device="cuda")
        for t,idx in enumerate(order.split(BATCH)):
            step = epoch*total+t+1
            progress = max(0.,(step-total)/(total*(EPOCHS-1)))
            lr = 3.e-4*min(1.,step/total)*(.55+.45*math.cos(math.pi*progress))
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                output = model(x[idx])
            loss = objective(output,y[idx],aux[idx])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if step==1:
                grads = {k:float(p.grad.norm()) for k,p in model.named_parameters()
                         if k in ("input.weight","trunk.0.qkv.weight","action.2.weight","digit.weight")}
                assert len(grads)==4 and min(grads.values())>0 and torch.isfinite(norm)
            opt.step()
            net_loss += loss.detach()*len(idx)
        valid = assess(predict(model,z),target)
        trace.append(dict(epoch=epoch+1,loss=float(net_loss)/n,**valid))
        assert np.isfinite(trace[-1]["loss"]) and np.isfinite(valid["error"])
        if valid["error"]<best:
            best,selected = valid["error"],epoch+1
            torch.save(model.state_dict(),path)
    model.load_state_dict(torch.load(path,weights_only=True,map_location="cuda"))
    changes = {k:float((v.detach().bfloat16().float()-initial[k].bfloat16().float()).norm())
               for k,v in model.named_parameters() if k in grads}
    assert min(changes.values())>0
    final = predict(model,z)
    reverse = predict(model,z.flip(1))
    assert torch.equal(final[0],reverse[0]) and torch.equal(final[1],reverse[1])
    check = assess(final,target)
    assert abs(check["error"]-best)<1.e-7
    torch.cuda.synchronize()
    return dict(n=n,cal=len(z),params=sum(p.numel() for p in model.parameters()),selected=selected,
                steps=total*EPOCHS,sha=sha256(path),grad=grads,cast_change=changes,swap_equal=True,
                initial=baseline,curve=trace,seconds=perf_counter()-start)


def main():
    a = arguments()
    seed = SEEDS[a.mode]
    start = perf_counter()
    jobs = os.environ["NINE_BANKS"]
    tr,va = [banks(a.out.parent,jobs,k) for k in ("train","cal")]
    meta = dict(seed=seed,bank=jobs,torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                sources=sources(),models={})
    print("available",len(tr["index"]),len(va["index"]),flush=True)
    for arm in np.random.default_rng(seed+65).permutation(ARMS).tolist():
        report = train_one(a.out,tr,va,seed,arm)
        print("fit",arm,"epoch",report["selected"],"s",round(report["seconds"],2),flush=True)
        meta["models"][arm] = report
        meta.update(seconds=perf_counter()-start,peak_cuda=torch.cuda.max_memory_allocated())
        (a.out/"fit.json").write_text(json.dumps(meta,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main()
