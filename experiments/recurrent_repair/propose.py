"""An alternative intervention at one purchase. Every policy funds itself."""
from time import perf_counter
import gzip
import json
import numpy as np
import torch

from experiments.adaptive_depth.replicate import arguments
from experiments.adaptive_depth.live import put
from experiments.decision_stability.model import sha256
from experiments.live_pairing.choice import ordinary, choose, edit
from experiments.live_pairing.execute import start, dispatch, allocate, WIDTH, SIZE
from .bank import init, sources, read
from .evaluate import fits, FILES, binary, signature, timed
from .tail import predict
from .model import ARMS, SEEDS
from .proposals import propose, digit_mass
from .selection import selected

FIXED = ("current","native","mean","mean-fixed","uncertain","certain","fixed","common","pivot")
FULL = (*FIXED,*(f"{arm}-{s}" for arm in ARMS for s in SEEDS))
LOCK = (*FILES,"FOLLOWUP.md","PILOT.md","proposals.py","proposal.slurm",
        "selection.py","pilot.py","propose.py","evidence/pilot-0.json")


def proposals(nets,x,h,pivot,names,option):
    p = h[:,2]
    choices = []
    cached = {}
    for name in names:
        if name=="current":
            sites,digits,a = choose(x,p,h,pivot,("current",),{})
            choices.append(edit(x,sites,digits,a[0]))
            continue
        action = option
        if name in ("uncertain","certain"):
            q = digit_mass(p)
            action = "bridge-4" if name=="uncertain" else "certain-4"
        elif name in ("mean","mean-fixed"):
            q = digit_mass(h[:,2:].mean(1))
            if name=="mean-fixed":
                action = "fixed"
        elif name=="native":
            q = digit_mass(p)
        else:
            key = "pooled-17" if name in ("fixed","pivot","common") else name
            if key not in cached:
                arm,seed = key.split("-")
                z,_ = predict(nets[arm,int(seed)],x,h,arm)
                cached[key] = z[:,-1].softmax(-1)
            q = cached[key]
            if name=="fixed":
                action = "fixed"
        trial = propose(x,p,q,action)
        if name in ("pivot","common"):
            agree = trial[:,0]==trial[:,1]
            if name=="pivot":
                trial = torch.where(agree[:,None],x[:,None],trial)
            else:
                trial = torch.where(agree[:,None],trial,x[:,None])
        choices.append(trial)
    return torch.stack(choices)


def solve(model,x,nets,names,option):
    # All private edits are discarded. Any surviving policy at the same purchase
    # therefore has exactly the same ordinary parent at that purchase.
    w,n = len(names),len(x)
    b,s,p,c,g,stopped = start(model,x)
    calls = 6*n//WIDTH
    work = np.full((w,n),6,np.int16)
    remaining = np.full((w,n//WIDTH),640,int)
    active = np.broadcast_to(~stopped.cpu().numpy(),(w,n)).copy()
    best = c[None].expand(w,-1).clone()
    grid = g[None].expand(w,-1,-1).clone()
    p6,p8 = p.clone(),torch.zeros_like(p)
    previous = torch.zeros(n,2,81,9,device=p.device)
    pivot = torch.zeros(n,dtype=torch.long,device=p.device)
    fork = {}

    def save(value,answer):
        use = funded&(value>best[:,rows])
        best[:,rows] = torch.where(use,value,best[:,rows])
        grid[:,rows] = torch.where(use[:,:,None],answer,grid[:,rows])

    for purchase in range(30):
        mask = allocate(active,c.cpu().numpy(),remaining,4)
        ids = np.flatnonzero(mask.any(0))
        if not len(ids):
            break
        rows = torch.as_tensor(ids,device=p.device)
        funded = torch.as_tensor(mask[:,ids],device=p.device)
        if purchase%2==0:
            tokens = b["inputs"][rows]
            if purchase==2:
                assert mask[:,ids].all() and (work[:,ids]==14).all()
                h = torch.cat((torch.stack((p6[rows],p8[rows],p[rows]),1),previous[rows]),1)
                repl = proposals(nets,tokens,h,pivot[rows],names,option)
                fork = dict(rows=ids,history=h,choices=repl,prior_grid=grid[:,rows])
            else:
                change,loc = ordinary(tokens,p[rows],None)
                repl = change[None]
                if purchase==0:
                    pivot[rows] = loc
            count = len(repl)
            copies = rows.repeat_interleave(2).repeat(count)
            _,child,value,answer,k = dispatch(model,b,s,copies,repl.reshape(-1,81))
            calls += k
            for i in range(2):
                save(value[i::2].reshape(count,len(ids)),answer[i::2].reshape(count,len(ids),81))
            if purchase==0:
                previous[rows] = child.reshape(len(ids),2,81,9)
            if purchase==2:
                fork["post_grid"] = grid[:,rows]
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
        active = mask & (best.cpu().numpy()<.98) & (work<126)
    assert np.all(work.reshape(w,-1,WIDTH).sum(2)+remaining==1024)
    for row in work:
        assert np.array_equal(fork["rows"],np.flatnonzero(row>=18))
    return dict(grid=grid.cpu().numpy(),work=work,calls=calls,best=best,fork=fork)


def record(q,names,x,y):
    info = q["fork"]
    idx = info["rows"]
    output = {}
    for i,name in enumerate(names):
        proposed = info["choices"][i].cpu().numpy()
        changed = proposed!=x[idx,None]
        right = (proposed==y[idx,None])|~changed
        all_true = right.all(2)
        clean = all_true.any(1)
        output[name] = dict(correct=binary((q["grid"][i]==y).all(1)),
            post=binary((info["post_grid"][i].cpu().numpy()==y[idx]).all(1)),
            covered=binary(clean),both=binary(all_true.all(1)),work=q["work"][i].tolist(),
            proposed=signature(proposed),grid=signature(q["grid"][i]),best=signature(q["best"][i].cpu().numpy()),
            changed=int(changed.sum()),wrong=int((~right).sum()))
    return dict(rows=idx.tolist(),policies=output,hist=signature(info["history"].cpu().numpy()))

def witness(seen,q,x,y,j,nets):
    r = q["fork"]
    a,b = FULL.index("pooled-17"),FULL.index("current")
    idx = r["rows"]
    left,right = [(q["grid"][i,idx]==y[idx]).all(1) for i in (a,b)]
    for name,keep in (("gain",left&~right),("loss",right&~left)):
        if name in seen or not keep.any():
            continue
        i = int(np.flatnonzero(keep)[0])
        row = idx[i]
        tokens = torch.as_tensor(x[idx],device="cuda",dtype=torch.int32)
        h = r["history"]
        z,_ = predict(nets["pooled",17],tokens,h,"pooled")
        posterior = z[i,-1].softmax(-1).cpu().numpy()
        p = digit_mass(h[i,2]).cpu().numpy()
        pair = r["choices"][a,i].cpu().numpy()
        sites = np.flatnonzero((pair!=x[row]).any(0))
        assert len(sites)==5
        col = np.arange(len(sites))
        proposed = pair[:,sites].astype(int)-2
        seen[name] = dict(index=int(j*SIZE+row),sites=sites.tolist(),
            digits=(proposed+1).tolist(),truth=(y[row,sites]-1).tolist(),
            original=p[sites[col],proposed].tolist(),predicted=posterior[sites[col],proposed].tolist(),
            post=[bool((r["post_grid"][k,i].cpu().numpy()==y[row]).all()) for k in (a,b)])

@torch.inference_mode()
def main():
    a = arguments()
    start_at = perf_counter()
    spec = selected()
    assert spec["advance"]
    option = spec["option"]
    model,base,meta = init(a)
    nets = fits(a.out.parent)
    cal,_ = read(a,"cal",base)
    warm = cal[:SIZE]
    solve(model,warm,nets,FULL,option)
    x,y = read(a,"test",base)
    meta.update(sources=sources(LOCK),option=option,waves=[],examples={})
    for j in range(12*a.mode,12*(a.mode+1)):
        sl = slice(j*SIZE,(j+1)*SIZE)
        names = ("all","current","pooled-17")
        order = np.random.default_rng(18182+j).permutation(names).tolist()
        logs,timers = {},{}
        for key in order:
            arms = FULL if key=="all" else (key,)
            q,sec = timed(solve,model,x[sl],nets,arms,option)
            logs[key] = record(q,arms,x[sl],y[sl])
            if key=="all":
                witness(meta["examples"],q,x[sl],y[sl],j,nets)
            timers[key] = dict(seconds=sec,calls=q["calls"])
            del q
        item = logs["all"]
        for key in names[1:]:
            assert item["rows"]==logs[key]["rows"] and item["hist"]==logs[key]["hist"]
            assert item["policies"][key]==logs[key]["policies"][key],(j,key)
        meta["waves"].append(dict(wave=j,order=order,timing=timers,parity=True,**item))
        print("verified wave",j,"seconds",round(perf_counter()-start_at,1),flush=True)
    meta.update(seconds=perf_counter()-start_at,peak_cuda=torch.cuda.max_memory_allocated())
    file = a.out/"proposal.json.gz"
    file.write_bytes(gzip.compress(json.dumps(meta,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    print("verified",sha256(file),flush=True)


if __name__=="__main__":
    main()
