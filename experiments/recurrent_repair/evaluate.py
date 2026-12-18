"""Prespecified exact-grid evaluation, with live replay and paired controls."""
import gzip
import json
from time import perf_counter

import numpy as np
import torch

from experiments.adaptive_depth.replicate import arguments
from experiments.decision_stability.model import sha256
from experiments.live_pairing.execute import solve, SIZE, WIDTH
from .bank import HERE, arrays, flags, init, read, sources
from .model import ARMS, SEEDS, Repair, grids
from .tail import live, continuation, repair, predict, parity, survivors
from .train import TRAIN_FILES, signature

EXTRA = ("frozen","first","second")
TIMED = ("ordinary","next","exchange","parent")
FILES = (*TRAIN_FILES,"evidence/train-cluster.json","ASSESSMENT.md","tail.py","evaluate.py")


def fits(root):
    ledger = json.loads((HERE/"evidence/train-cluster.json").read_text())
    nets = {}
    for seed,(j,name) in zip(SEEDS,ledger["raw"].items(),strict=True):
        job = root/j
        assert sha256(job)==ledger["hashes"][name]
        meta = json.loads(job.read_text())
        assert meta["seed"]==seed and meta["sources"]==sources(TRAIN_FILES)
        for arm in ARMS:
            path = job.parent/(arm+".pt")
            assert sha256(path)==meta["models"][arm]["sha"]
            net = Repair(np.zeros((4,81,81),np.float32))
            net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            assert signature(net.maps.numpy())==meta["maps"]
            nets[arm,seed] = net.cuda().eval()
    return nets


def timed(call,*args):
    torch.cuda.synchronize()
    start = perf_counter()
    out = call(*args)
    torch.cuda.synchronize()
    return out,perf_counter()-start


def execute(model,nets,x,index):
    # No target is available here. Each marginal pass starts from the same parent.
    q,elapsed = timed(live,model,x)
    log = dict(current=dict(seconds=elapsed,calls=q["calls"]))
    output = {"current":q["grid"][0]}
    order = np.random.default_rng(18181+index).permutation(TIMED).tolist()
    for arm in order:
        if arm in ("ordinary","next"):
            (ans,calls),sec = timed(continuation,model,q,arm=="next")
        else:
            (ans,calls),sec = timed(repair,nets[arm,17],q,arm)
        log[arm] = dict(seconds=sec,calls=calls)
        output[arm] = ans
    parity(q,solve(model,x,("current",),{}))
    return q,log,output,order


def binary(x):
    return x.astype(np.uint8).tolist()


def score(q,nets):
    ids = q["fork"]["rows"]
    x = q["b"]["inputs"][ids]
    h = q["fork"]["history"]
    result,examples = {},{}
    for seed in SEEDS:
        for arm in (*ARMS,*EXTRA):
            key = "exchange" if arm in EXTRA else arm
            obs = "exchange" if arm=="frozen" else arm
            z,s = predict(nets[key,seed],x,h,obs,"static" if arm=="frozen" else None)
            assert torch.isfinite(z).all() and torch.isfinite(s).all()
            g = grids(z,x[:,None])
            p = grids(s,x[:,None])
            result[f"{arm}-{seed}"] = torch.cat((g,p),1).cpu().numpy().astype(np.uint8)
            if seed==17 and arm in ("exchange","independent","parent"):
                examples[arm] = z.softmax(-1).cpu().numpy()
    mean = h[:,2:].mean(1)
    return result,examples,grids(mean,x).cpu().numpy()

def witnesses(data,result,prob,hard,missing,seen):
    y = data["y"]
    def right(arm):
        return (result[f"{arm}-17"][:,2]==y).all(1)
    ok,ind,par = map(right,("exchange","independent","parent"))
    base = (data["final"]==y).all(1)
    live_mask = data["confidence"]<.98
    asks = dict(win=hard&ok&~ind,loss=hard&~ok&ind,new_digit=missing&ok,
                parent_new=missing&par,rescue=live_mask&ok&~base,damage=live_mask&base&~ok,
                parent_rescue=live_mask&par&~base,parent_damage=live_mask&~par&base)
    for k,mask in asks.items():
        if k in seen or not mask.any():
            continue
        i = int(np.flatnonzero(mask)[0])
        earlier = data["hist"][i].argmax(2)+2
        e,j,p = [result[f"{v}-17"][i,2] for v in ("exchange","independent","parent")]
        if k in ("parent_new","new_digit"):
            diff = (earlier!=y[i]).all(0)&(data["prior"][i]!=y[i])
        elif k in ("win","loss"):
            diff = e!=j
        else:
            diff = (p if k.startswith("parent") else e)!=data["final"][i]
        sites = np.flatnonzero(diff&(data["x"][i]==1))
        if not len(sites):
            continue
        site = int(sites[0])
        ans = int(y[i,site])
        trace = {}
        for arm,z in prob.items():
            value = z[i,:,site]
            trace[arm] = dict(top=(value.argmax(1)+1).tolist(),truth=value[:,ans-2].tolist())
        seen[k] = dict(index=int(data["index"][i]),site=site,answer=ans-1,
                       incoming=(earlier[:,site]-1).tolist(),trace=trace,
                       incoming_truth=data["hist"][i,:,site,ans-2].tolist(),
                       final=int(data["final"][i,site])-1,prior=int(data["prior"][i,site])-1)

def projection_audit(grid,x,y,idx):
    g,z,t = grid[idx],x[idx],y[idx]
    clue = z!=1
    return dict(changed=int(((g!=z)&clue).any(1).sum()),
                invalid=int(((g<2)&~clue).any(1).sum()),
                restored=int(((g==t)|clue).all(1).sum()))


def wave(model,nets,x,y,j,seen):
    q,timing,live_out,order = execute(model,nets,x,j)
    table,probs,vote = score(q,nets)
    idx,local = survivors(q)
    ids = q["fork"]["rows"]
    for k in ("exchange","parent"):
        expected = q["grid"][0].copy()
        expected[idx] = table[k+"-17"][local,2]
        assert np.array_equal(expected,live_out[k])
    data = arrays(q,x,y,j*SIZE)
    assert np.array_equal(local,np.flatnonzero(data["confidence"]<.98))
    hard,missing = flags(data)
    witnesses(data,table,probs,hard,missing,seen)
    exact = {k:binary((v==y).all(1)) for k,v in live_out.items()}
    audit = {k:projection_audit(v,x,y,idx) for k,v in live_out.items()}
    models = {k:binary((v==y[ids,None]).all(-1).T) for k,v in table.items()}
    return dict(index=j,order=order,timing=timing,parity=True,projection=audit,
                ids=ids.tolist(),work=q["work"][0].tolist(),
                confidence=data["confidence"].tolist(),history=signature(data["hist"]),
                hard=binary(hard),missing=binary(missing),live=exact,models=models,
                prior=binary((data["prior"]==y[ids]).all(1)),post=binary((data["post"]==y[ids]).all(1)),
                mean=binary((vote==y[ids]).all(1)),digest={k:signature(v) for k,v in live_out.items()})


@torch.inference_mode()
def main():
    a = arguments()
    start = perf_counter()
    model,base,record = init(a)
    nets = fits(a.out.parent)
    cal,_ = read(a,"cal",base)
    execute(model,nets,cal[:SIZE],-1)
    x,y = read(a,"test",base)
    record.update(sources=sources(FILES),waves=[],examples={})
    for j in range(12*a.mode,12*(a.mode+1)):
        sl = slice(j*SIZE,(j+1)*SIZE)
        item = wave(model,nets,x[sl],y[sl],j,record["examples"])
        record["waves"].append(item)
        print("verified wave",j,"seconds",round(perf_counter()-start,1),flush=True)
    record.update(seconds=perf_counter()-start,peak_cuda=torch.cuda.max_memory_allocated())
    file = a.out/"evaluate.json.gz"
    file.write_bytes(gzip.compress(json.dumps(record,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    print("verified",sha256(file),flush=True)


if __name__=="__main__":
    main()
