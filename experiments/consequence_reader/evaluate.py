"""Protocol-locked final assessment with exact standalone parity at native precision."""
import gzip
import json
from time import perf_counter

import numpy as np
import torch

from experiments.decision_stability.model import sha256
from experiments.recurrent_repair.control import solve as old_solver
from experiments.recurrent_repair.evaluate import timed, binary, signature
from .common import args, sources, records, init, read, B
from .model import Consequence, ARMS
from .train import FILES, SEEDS, jobs
from .policy import ALL, SERIAL, solve

EXTRA = (*FILES,"evidence/train-cluster.json","TEST.md","policy.py","evaluate.py")
CORE = ("frozen","paired-101","guesses-101","rotate","serial")
OTHER = tuple(k for k in ALL if k not in CORE)


def readers(root,nets):
    result = {}
    for folder,item in records(root,"train",5):
        assert item["sources"]==sources(FILES)
        assert set(item["models"])=={f"{k}-{s}" for k,s in jobs(item["mode"])}
        for name,meta in item["models"].items():
            file = folder/(name+".pt")
            assert sha256(file)==meta["sha"]
            net = Consequence(nets["parent",17].maps.cpu())
            net.load_state_dict(torch.load(file,weights_only=True,map_location="cpu"))
            assert signature(net.maps.numpy())==item["maps"]
            k,s = name.split("-")
            result[k,int(s)] = net.cuda().eval()
            assert torch.equal(net.maps,nets["parent",17].maps)
    assert len(result)==len(ARMS)*len(SEEDS)
    return result


def charges(work,k):
    """Deduce the physical standalone work independently from per-puzzle purchases."""
    work = np.asarray(work)
    def count(t):
        return int((work>=t).sum())
    def pad(n):
        return n+(-n)%64
    n = len(work)
    first,second,late = count(8),count(10),count(18)
    billed = 6*n + (2*(pad(first)+pad(second)) if k==SERIAL else 2*pad(2*second))
    for j in range(1,30):
        num = count(10+4*j)
        billed += 4*pad(num) if j%2 else 2*pad(2*num)
    extra = 1+int(k=="rotate")
    learned = 0 if k in ("serial","frozen","rotate","avoid") else late
    return dict(steps=billed,prior=first+late*extra,padded_prior=pad(first)+pad(late)*extra,
                correction=learned,padded_correction=pad(learned))


def parity(q,direct,name):
    i = ALL.index(name)
    assert direct["charges"]==charges(direct["work"][0],name)
    for k in q["obs"]:
        assert torch.equal(q["obs"][k],direct["obs"][k]),(name,k)
    for k in ("ids","first","second"):
        assert np.array_equal(q[k],direct[k]),(name,k)
    for k in ("grid","work"):
        assert np.array_equal(q[k][i],direct[k][0]),(name,k)
    for k in ("trial","cand","val","post","best","logits"):
        assert torch.equal(q[k][i],direct[k][0]),(name,k)
    for k in ("raw","prior"):
        assert torch.equal(q[k],direct[k]),(name,k)


def historical(q,old):
    i = ALL.index("frozen")
    for field in ("grid","work"):
        assert np.array_equal(old[field][0],q[field][i]),field
    assert torch.equal(old["best"][0],q["best"][i])
    a,b = old["info"][0],old["info"][2]
    assert np.array_equal(q["ids"],b["ids"])
    ix = np.searchsorted(a["ids"],q["ids"])
    assert torch.equal(q["raw"],a["cand"][0,ix])
    assert torch.equal(q["obs"]["edit"],a["trial"][0,ix])
    assert torch.equal(q["prior"],b["prior"][0])
    for key in ("trial","cand","post"):
        assert torch.equal(q[key][i],b[key][0]),key


def validate(q):
    i,j = ALL.index("frozen"),ALL.index("rotate")
    for field in ("trial","cand","val"):
        assert torch.equal(q[field][i,:,0],q[field][j,:,0]),field
    x = q["obs"]["x"]
    t = q["trial"]
    changed = t!=x[None,:,None]
    assert ((x[None,:,None]==1)|~changed).all()
    assert (changed.sum(-1)==5).all()
    solo = t[[k for k in range(len(t)) if k!=j]]
    assert ((solo[:,:,0]!=solo[:,:,1]).sum(2)==1).all()
    avoid = t[ALL.index("avoid")]
    repeated = (avoid[:,:,None]==q["obs"]["edit"][:,None])&(avoid[:,:,None]!=x[:,None,None])
    assert not repeated.any()


def examples(q,y,j):
    ids = q["ids"]
    result = {}
    keys = ("paired-101","frozen","guesses-101","proxy-101","first-101",
            "second-101","mean-101","range-101","unbound-101","crossed-101")
    idx = [ALL.index(k) for k in keys]
    success = (q["grid"][idx][:,ids]==y[ids]).all(-1)
    post = (q["post"][idx].cpu().numpy()==y[ids]).all(-1)
    missed = ~((q["raw"].cpu().numpy()==y[ids,None]).all(-1).any(1)|
               (q["prior"].cpu().numpy()==y[ids]).all(-1))
    raw_ok = (q["cand"][idx].cpu().numpy()==y[ids][None,:,None]).all(-1).any(2)
    records = dict(gain=success[0]&~success[1],loss=success[1]&~success[0],
                   consequential=missed&success[0]&post[0]&raw_ok[0]&~raw_ok[1:].any(0)&~success[1:].any(0))
    def grid(a,x):
        return [[int(i),int(v-1)] for i,v in enumerate(a) if v!=x[i]]
    for tag,mask in records.items():
        where = np.flatnonzero(mask&missed)
        if not len(where):
            continue
        r = int(where[0])
        x = q["obs"]["x"][r].cpu().numpy()
        a,b = q["obs"]["edit"][r].cpu().numpy()
        pivot = int(np.flatnonzero(a!=b)[0])
        points = [int(a[pivot])-2,int(b[pivot])-2]
        def p(t):
            return t[pivot,points].cpu().tolist()
        pairs = {k:[grid(v,x) for v in q["trial"][i,r].cpu().numpy()] for k,i in zip(keys[:3],idx[:3])}
        result[tag] = dict(index=j*B+int(ids[r]),pivot=pivot,digits=[v+1 for v in points],
                    truth=int(y[ids[r],pivot])-1,untouched=p(q["obs"]["h"][r,1]),
                    response=[p(v) for v in q["obs"]["r"][r]],plans=pairs,
                    early=[grid(a,x),grid(b,x)],final=dict(zip(keys,success[:,r].tolist())),
                    immediate=dict(zip(keys,post[:,r].tolist())))
    return result


def outcomes(q,y,names):
    ids = q["ids"]
    target = y[ids]
    obs = q["obs"]
    x,early = [obs[k].cpu().numpy() for k in ("x","edit")]
    released = (q["raw"].cpu().numpy()==target[:,None]).all(-1)
    prior = (q["prior"].cpu().numpy()==target).all(1)
    blank = x==1
    cohort = dict(first=q["first"],second=q["second"],ids=ids.tolist(),prior=binary(prior),
                  released=binary(released.T),prefix=signature(early),natural=signature(obs["h"].cpu().numpy()),
                  responses=signature(obs["r"].cpu().numpy()),
                  early_errors=((early!=target[:,None])&(early!=x[:,None])).sum(2).T.tolist())
    sol = (q["grid"]==y).all(2)
    post = (q["post"].cpu().numpy()==target).all(2)
    exact = (q["cand"].cpu().numpy()==target[None,:,None]).all(3)
    edits = q["trial"].cpu().numpy()
    modified = edits!=x[None,:,None]
    errors = ((edits!=target[None,:,None])&modified).sum(3)
    repeated = ((edits[:,:,:,None]==early[None,:,None])&modified[:,:,:,None]).any(3).sum(3)
    z = q["logits"]
    labels = torch.as_tensor(target,device=z.device,dtype=torch.long)-2
    goal = labels[None,:,:,None].expand(len(names),-1,-1,1)
    ce = -z.log_softmax(-1).gather(-1,goal).squeeze(-1).cpu().numpy()
    tab = {}
    for i,k in enumerate(names):
        record = dict(correct=binary(sol[i]),grid=signature(q["grid"][i]),work=q["work"][i].tolist(),
                      post=binary(post[i]),exact=binary(exact[i].T),errors=errors[i].T.tolist(),
                      repeated=repeated[i].T.tolist(),proposal=signature(edits[i]),a=signature(edits[i,:,0]),
                      release_a=signature(q["cand"][i,:,0].cpu().numpy()))
        if k not in ("rotate","avoid"):
            record["nll"] = float(ce[i][blank].astype(float).sum())
        if k in ("paired-101","paired-151","paired-211"):
            changed = {}
            for rival in ("frozen","paired","guesses","proxy","first","second","mean","range",
                          "unbound","winner","late","crossed"):
                other = rival if rival=="frozen" else rival+"-"+k.split("-")[1]
                changed[rival] = binary((edits[i]!=edits[names.index(other)]).any((1,2)))
            record["changed"] = changed
        tab[k] = record
    cohort.update(policies=tab,blanks=int(blank.sum()))
    return cohort


def timers(j):
    # Every remaining policy is timed at least twice and checked independently.
    extra = OTHER[j%len(OTHER)]
    return (*CORE,extra)


def wave(model,nets,learned,x,y,j):
    clocks = timers(j)
    order = np.random.default_rng(19260+j).permutation(("all",*clocks)).tolist()
    runs,timing = {},{}
    for k in order:
        q,sec = timed(solve,model,x,nets,learned,ALL if k=="all" else (k,),j)
        runs[k] = q
        timing[k] = dict(seconds=sec,charges=q["charges"])
    full = runs["all"]
    validate(full)
    serial = runs[SERIAL]
    assert serial["charges"]==charges(serial["work"][0],SERIAL)
    assert serial["first"]==full["first"] and serial["second"]<=serial["first"]
    overlap = np.searchsorted(serial["ids"],full["ids"])
    assert np.array_equal(serial["ids"][overlap],full["ids"])
    for k in full["obs"]:
        assert torch.equal(full["obs"][k],serial["obs"][k][overlap]),k
    for k in clocks:
        if k!=SERIAL:
            parity(full,runs[k],k)
    # First use of targets follows every forward call and parity check.
    return dict(wave=j,order=order,timing=timing,parity=True,
                joint=outcomes(full,y,ALL),serial=outcomes(runs[SERIAL],y,(SERIAL,)),
                examples=examples(full,y,j))


@torch.inference_mode()
def main():
    a = args()
    start = perf_counter()
    model,nets,base,meta = init(a,EXTRA)
    learned = readers(a.out.parent,nets)
    cal,_ = read(a,"cal",base)
    sl = slice(a.mode*B,(a.mode+1)*B)
    warm = cal[sl]
    q = solve(model,warm,nets,learned,ALL,0)
    validate(q)
    historical(q,old_solver(model,warm,nets,("double-17",)))
    # Across five jobs every implementation must reproduce its standalone output.
    keys = ALL[a.mode::5]
    for k in keys:
        parity(q,solve(model,warm,nets,learned,(k,),0),k)
    serial = solve(model,warm,nets,learned,(SERIAL,),0)
    assert serial["second"]<=serial["first"]==q["first"]
    print("verified warmup",keys,round(perf_counter()-start,1),flush=True)
    del q,serial
    x,y = read(a,"test",base)
    meta.update(waves=[],warmup=list(keys),matched_old=True)
    for j in range(16*a.mode,16*(a.mode+1)):
        sl = slice(j*B,(j+1)*B)
        meta["waves"].append(wave(model,nets,learned,x[sl],y[sl],j))
        print("verified wave",j,round(perf_counter()-start,1),flush=True)
    meta.update(seconds=perf_counter()-start,peak_cuda=torch.cuda.max_memory_allocated())
    file = a.out/"evaluate.json.gz"
    file.write_bytes(gzip.compress(json.dumps(meta,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    print("verified",sha256(file),flush=True)


if __name__=="__main__":
    main()
