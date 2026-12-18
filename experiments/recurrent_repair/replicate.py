"""Independent held-in-source replication. Only the scoring code sees solutions."""
import gzip
import json
from time import perf_counter

import numpy as np
import torch

from experiments.adaptive_depth.replicate import arguments
from experiments.adaptive_depth.roll import observe, ready, probability
from experiments.adaptive_depth.live import put
from experiments.anchor_revision.trm_data import batch_for
from experiments.decision_stability.model import sha256
from experiments.live_pairing.choice import ordinary, choose, edit
from experiments.live_pairing.execute import dispatch, allocate, merge, WIDTH, SIZE
from .bank import init, sources, read, HERE
from .evaluate import fits, binary, signature, timed
from .tail import predict
from .model import SEEDS
from .proposals import propose, digit_mass
from .propose import solve as reference, LOCK

TYPES = ("parent","pooled","other","omit","early","double")
FIXED = ("current","mean-fixed","omit-current")
FULL = (*FIXED,*(f"{arm}-{s}" for arm in TYPES for s in SEEDS))
TIMED = ("current","parent-17","double-17","omit-17")
FILES = (*LOCK,"replication_inputs.py","replica.json","replica.json.gz","REPLICATION.md",
         "replication.slurm","replicate.py")


def fresh(a,base):
    spec = json.loads((HERE/"replica.json").read_text())
    assert spec["generator"]==sha256(HERE/"replication_inputs.py")
    assert spec["ids"]==sha256(HERE/"replica.json.gz")
    assert spec["previous_repair"]==sha256(HERE/"cohort.json")
    path = a.fresh/"replica.npz"
    assert sha256(path)==spec["files"]["replica"]
    with np.load(path,allow_pickle=False) as io:
        ids = io["ids"].tolist()
        assert ids==json.loads(gzip.decompress((HERE/"replica.json.gz").read_bytes()))["replica"]
        assert not set(ids)&set(base["train_ids"].tolist()+base["cal_ids"].tolist())
        x,y = io["x"],io["y"]
    assert x.shape==y.shape==(48*SIZE,81)
    assert np.all((x==1)|(x==y))
    return x,y


def different_site(x,p,q,pair):
    """Keep A, send B to the next smallest gap beyond all five marked blanks."""
    gap = p.sort(-1,descending=True).values
    gap = (gap[:,:,0]-gap[:,:,1]).masked_fill(pair[:,0]!=1,torch.inf)
    target = gap.argmin(1)
    r = torch.arange(len(x),device=x.device)
    shared = torch.where(pair[:,0]==pair[:,1],pair[:,0],x)
    shared[r,target] = (q[r,target].argmax(1)+2).to(x.dtype)
    return torch.stack((pair[:,0],shared),1)


def begin(model,x):
    def chunk(v):
        b = batch_for(v,"cuda")
        state = model.initial(b)
        for t in range(1,7):
            state,z = model.step(state,b)
            if t==2:
                p2 = probability(z)
            if t==4:
                p4 = probability(z)
        p,c,g = observe(z,b["inputs"])
        return b,state,p,c,g,ready(p,p4,b["inputs"]),p2,p4
    parts = [chunk(v) for v in np.split(x,len(x)//WIDTH)]
    b = {k:torch.cat([d[0][k] for d in parts]) for k in parts[0][0]}
    return b,merge([d[1] for d in parts]),*(torch.cat([d[t] for d in parts]) for t in range(2,8))


def guided(nets,tokens,h,seed,key="parent"):
    z,_ = predict(nets[key,seed],tokens,h,key)
    q = z[:,-1].softmax(-1)
    return q,propose(tokens,h[:,2],q,"shift-4")


def requests(nets,names,stage,tokens,h):
    """Return unique choices and a lookup. Omitting a pair means no active purchase."""
    p = h[:,2]
    choices,lookup = {},[]
    for name in names:
        arm = name.split("-")[0]
        if stage==0:
            action = "ordinary"
            if arm in ("early","double"):
                action = "parent-"+name.split("-")[1]
            elif arm=="omit":
                lookup.append(None)
                continue
        else:
            action = name
            if name=="omit-current" or arm=="early":
                action = "current"
            elif arm in ("omit","double"):
                action = "parent-"+name.split("-")[1]
        if action not in choices:
            if action=="ordinary":
                z = ordinary(tokens,p,None)[0]
            elif action=="current":
                sites,digits,k = choose(tokens,p,h,torch.zeros_like(p[:,0,0],dtype=torch.long),("current",),{})
                z = edit(tokens,sites,digits,k[0])
            elif action=="mean-fixed":
                z = propose(tokens,p,digit_mass(h[:,2:].mean(1)),"fixed")
            else:
                kind,seed = action.split("-")
                q,z = guided(nets,tokens,h,int(seed),"pooled" if kind=="pooled" else "parent")
                if kind=="other":
                    z = different_site(tokens,p,q,z)
            choices[action] = z
        lookup.append(list(choices).index(action))
    return torch.stack(list(choices.values())),lookup


def solve(model,x,nets,names):
    n,w = len(x),len(names)
    b,s,p,c,g,stopped,p2,p4 = begin(model,x)
    calls = 6*n//WIDTH
    work = np.full((w,n),6,np.int16)
    remaining = np.full((w,n//WIDTH),640,int)
    active = np.broadcast_to(~stopped.cpu().numpy(),(w,n)).copy()
    best = c[None].expand(w,-1).clone()
    grid = g[None].expand(w,-1,-1).clone()
    p6,p8 = p.clone(),torch.zeros_like(p)
    previous = torch.zeros(n,2,81,9,device=p.device)
    skip = np.array([a.startswith("omit") for a in names])[:,None]
    info = {}
    repair_calls = 0

    def save(value,answer):
        use = funded&(value>best[:,rows])
        best[:,rows] = torch.where(use,value,best[:,rows])
        grid[:,rows] = torch.where(use[:,:,None],answer,grid[:,rows])

    for purchase in range(31):
        bypass = active & skip & (purchase==0)
        mask = allocate(active&~bypass,c.cpu().numpy(),remaining,4)
        ids = np.flatnonzero(mask.any(0))
        if not len(ids):
            if bypass.any():
                active = bypass
                continue
            break
        rows = torch.as_tensor(ids,device=p.device)
        funded = torch.as_tensor(mask[:,ids],device=p.device)
        if purchase%2==0:
            tokens = b["inputs"][rows]
            if purchase<=2:
                stack = (p2,p4,p6) if purchase==0 else (p6,p8,p)
                h = torch.cat((torch.stack([t[rows] for t in stack],1),previous[rows]),1)
                z,lookup = requests(nets,names,purchase,tokens,h)
                # Only standalone passes are timed. Shared proposal counts do not estimate cost.
                if w==1 and (purchase==2 or names[0].startswith("double")):
                    repair_calls += (len(ids)+WIDTH-1)//WIDTH
            else:
                z = ordinary(tokens,p[rows],None)[0][None]
            expanded = rows.repeat_interleave(2).repeat(len(z))
            _,child,value,answer,k = dispatch(model,b,s,expanded,z.reshape(-1,81))
            calls += k
            value = value.reshape(len(z),len(ids),2)
            answer = answer.reshape(len(z),len(ids),2,81)
            if purchase<=2:
                # Any dummy index for a skipped first purchase is completely masked.
                take = torch.as_tensor([0 if j is None else j for j in lookup],device=p.device)
                if purchase==0 and "current" in names:
                    ix = lookup[names.index("current")]
                    previous[rows] = child.reshape(len(z),len(ids),2,81,9)[ix]
                value,answer = value[take],answer[take]
                info[purchase] = dict(ids=ids,mask=mask[:,ids],trial=z[take],
                                      value=value,cand=answer,prior=grid[:,rows])
            for lane in range(2):
                save(value[:,:,lane],answer[:,:,lane])
            if purchase<=2:
                info[purchase]["post"] = grid[:,rows]
        else:
            for i in range(4):
                state,now,value,answer,k = dispatch(model,b,s,rows)
                put(s,rows,state)
                calls += k
                save(value[None],answer[None])
                if purchase==1 and i==1:
                    p8[rows] = now
            p[rows],c[rows] = now,value
        work[mask] += 4
        active = bypass | (mask & (best.cpu().numpy()<.98) & (work<126))
    assert np.all(work.reshape(w,-1,WIDTH).sum(2)+remaining==1024) and work.max()<=126
    assert 2 in info
    return dict(grid=grid.cpu().numpy(),work=work,best=best,calls=calls,aux=repair_calls,info=info)

def verify(full):
    f = full["info"][2]
    base = f["mask"][FULL.index("current")]
    for seed in SEEDS:
        i,k,j = [FULL.index(a+"-"+str(seed)) for a in ("parent","omit","other")]
        mask = f["mask"][i]
        assert np.array_equal(mask,base) and np.array_equal(mask,f["mask"][j])
        assert (f["mask"][k]|~mask).all()
        assert torch.equal(f["trial"][i,mask],f["trial"][k,mask])
        for key in ("trial","cand","value"):
            assert torch.equal(f[key][i,mask,0],f[key][j,mask,0]),key
        assert (f["trial"][i,mask,1]!=f["trial"][j,mask,1]).sum(1).eq(2).all()
    assert (f["mask"][FULL.index("omit-current")]|~base).all()


def check_direct(full,out,name,old):
    i = FULL.index(name)
    for k in ("grid","work"):
        assert np.array_equal(full[k][i],out[k][0]),(name,k)
    assert torch.equal(full["best"][i],out["best"][0])
    f = full["info"][2]
    mask = f["mask"][i]
    if old:
        direct = out["fork"]
        assert np.array_equal(f["ids"][mask],direct["rows"])
        assert torch.equal(f["trial"][i,mask],direct["choices"][0])
        assert torch.equal(f["post"][i,mask],direct["post_grid"][0])
    else:
        for stage,r in out["info"].items():
            f = full["info"][stage]
            mask = f["mask"][i]
            assert np.array_equal(f["ids"][mask],r["ids"])
            for key in ("trial","post","value","cand"):
                assert torch.equal(f[key][i,mask],r[key][0]),(name,stage,key)


def outcome(q,x,y):
    # This is the first point in a wave where target grids enter.
    records = {}
    for i,k in enumerate(FULL):
        row = dict(correct=binary((q["grid"][i]==y).all(1)),
                   work=q["work"][i].tolist(),grid=signature(q["grid"][i]))
        for stage,f in q["info"].items():
            mask = f["mask"][i]
            ids = f["ids"][mask]
            if not len(ids):
                continue
            def values(name):
                return f[name][i,mask].cpu().numpy()
            edits = values("trial")
            target = y[ids]
            raw = values("cand")
            eligible = (edits!=x[ids,None])
            right = (edits==target[:,None])|~eligible
            assert np.all((x[ids,None]==1)|~eligible)
            a,b = edits[:,0],edits[:,1]
            difference = a!=b
            pivot = ((a==target)|(b==target))&difference
            row["start" if stage==0 else "trial"] = dict(ids=ids.tolist(),
                    before=binary((values("prior")==target).all(1)),
                    after=binary((values("post")==target).all(1)),
                    exact=binary((raw==target[:,None]).all(2).T),
                    pivot=binary(pivot.any(1)),covered=binary(right.all(2).any(1)),
                    changes=int(eligible.sum()),proposal=signature(edits),
                    first=signature(raw[:,0]),first_conf=signature(values("value")[:,0]))
        records[k] = row
    return records


def wave(model,nets,x,y,j):
    order = np.random.default_rng(18140+j).permutation(("all",*TIMED)).tolist()
    timing,outputs = {},{}
    for k in order:
        if k in ("current","parent-17"):
            q,t = timed(reference,model,x,nets,(k,),"shift-4")
            q["aux"] = 0 if k=="current" else (len(q["fork"]["rows"])+WIDTH-1)//WIDTH
        else:
            q,t = timed(solve,model,x,nets,FULL if k=="all" else (k,))
        outputs[k] = q
        timing[k] = dict(seconds=t,calls=q["calls"],aux=q["aux"] if k!="all" else None)
    all_rows = outputs["all"]
    verify(all_rows)
    for name in TIMED:
        check_direct(all_rows,outputs[name],name,name in ("current","parent-17"))
    return dict(wave=j,order=order,timing=timing,parity=True,policies=outcome(all_rows,x,y))


@torch.inference_mode()
def main():
    a = arguments()
    start = perf_counter()
    model,base,meta = init(a)
    nets = fits(a.out.parent)
    cal,_ = read(a,"cal",base)
    warm = cal[:SIZE]
    # Exercise the different scheduling cases on calibration without opening any test records.
    warmup = solve(model,warm,nets,FULL)
    verify(warmup)
    for name in TIMED:
        old = name in ("current","parent-17")
        q = reference(model,warm,nets,(name,),"shift-4") if old else solve(model,warm,nets,(name,))
        check_direct(warmup,q,name,old)
    del warmup,q
    print("calibration parity passed",round(perf_counter()-start,1),flush=True)
    x,y = fresh(a,base)
    meta.update(sources=sources(FILES),waves=[])
    for j in range(12*a.mode,12*(a.mode+1)):
        sl = slice(j*SIZE,(j+1)*SIZE)
        item = wave(model,nets,x[sl],y[sl],j)
        meta["waves"].append(item)
        print("verified wave",j,"seconds",round(perf_counter()-start,1),flush=True)
    meta.update(seconds=perf_counter()-start,peak_cuda=torch.cuda.max_memory_allocated())
    file = a.out/"replicate.json.gz"
    file.write_bytes(gzip.compress(json.dumps(meta,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    print("verified",sha256(file),flush=True)


if __name__=="__main__":
    main()
