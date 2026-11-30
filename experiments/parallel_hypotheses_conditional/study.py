"""Train/evaluate learned case-conditioned factor propagation on unaugmented Sudoku."""
import argparse
import csv
import hashlib
import json
import os
import platform
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
SEEDS = (17, 43, 107)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def split_data(data, cohort, prior):
    manifest = json.loads(cohort.read_text())
    old = json.loads(prior.read_text())
    assert sha(cohort.read_bytes()) == old["cohort_manifest_sha256"]
    assert sha(data.read_bytes()) == old["train_file_sha256"]
    with np.load(data, allow_pickle=False) as z:
        x, y, ids = z["x"], z["y"], z["ids"].tolist()
    all_ids = set(ids)
    assert len(all_ids) == len(ids) == 8192
    blocked = set().union(*(manifest[k] for k in ("original_ids", "dev_ids", "heldout_ids")))
    pool = all_ids - blocked
    previous = {row["id"] for row in old["rows"]}
    assert len(previous) == 256 and previous <= pool
    def rank(key, group):
        return sorted(group, key=lambda i: sha((key+i).encode()))
    reserve = set(rank("ph4-master/", pool)[-2048:]) | set(rank("ph4-master/", pool-previous)[-2048:])
    available = rank("ph-c-v1/", pool-reserve-previous)
    dev, train = available[:256], available[256:]
    assert not (set(train) | set(dev)) & (previous | reserve | blocked)
    index = {k:i for i,k in enumerate(ids)}
    def rows(keys):
        ix = [index[k] for k in keys]
        return torch.from_numpy(x[ix].astype("int64")), torch.from_numpy(y[ix].astype("int64"))
    return rows(train), rows(dev), dev, dict(train_ids=train, dev_ids=dev, blocked_master_count=len(reserve),
        source_sha256=old["train_file_sha256"], cohort_sha256=old["cohort_manifest_sha256"],
        train_hash=sha("\n".join(train).encode()), dev_hash=sha("\n".join(dev).encode()))


def group_order():
    groups = [[] for _ in range(4)]
    for r in range(9):
        for c in range(9):
            for d in range(9):
                i = 81*r+9*c+d
                for g,(a,b) in enumerate(((r*9+c,d),(r*9+d,c),(c*9+d,r),
                                          ((r//3*3+c//3)*9+d,(r%3)*3+c%3))):
                    groups[g].append((a,b,i))
    return torch.tensor([[i for _,_,i in sorted(items)] for items in groups])


class Engine(nn.Module):
    def __init__(self):
        super().__init__()
        order = group_order()
        self.register_buffer("order", order)
        self.register_buffer("inverse", order.argsort(1))
        self.gain = nn.Parameter(torch.full((1,4,1), 1.))
        self.damp = nn.Parameter(torch.full((1,4,1), .5))
        self.cavity_gain = nn.Parameter(torch.zeros(1,4,1))
        self.residual = nn.Parameter(torch.randn(1,4,3) * .03)
        self.bias = nn.Parameter(torch.zeros(1,4,1))
        self.verify = nn.Sequential(nn.Linear(5,12), nn.Tanh(), nn.Linear(12,1))

    def step(self, unary, m):
        batch = len(unary)
        total = unary + m.sum(dim=1)
        cavity = total[:,None] - m
        grouped = cavity.gather(2, self.order.expand(batch,-1,-1)).reshape(batch,4,81,9)
        values, indices = grouped.topk(2, dim=-1)
        # Excluding each proposition gives the largest competing incoming cavity score.
        major = values[...,0:1].expand_as(grouped).scatter(-1,indices[...,0:1],values[...,1:2])
        competitor = major.reshape(batch,4,729).gather(2,self.inverse.expand(batch,-1,-1))
        a,b,c = self.residual.split(1,dim=-1)
        effect = -self.gain*competitor + self.cavity_gain*cavity + self.bias + a*torch.tanh(b*cavity+c*competitor)
        target = 8*torch.tanh(effect/8)
        return torch.lerp(m,target,self.damp.sigmoid())

    def roll(self, unary, m, steps):
        for _ in range(steps):
            m = self.step(unary, m)
        return m

    def logits(self, unary, m):
        return (unary + m.sum(dim=1)).reshape(-1,81,9)

    def initial(self, x):
        clue = F.one_hot(x,10)[:,:,1:].float()
        return ((2*clue-1)*8*(x!=0).unsqueeze(2)).reshape(-1,729)

    def forward(self, x, mode="case", control=None):
        n = len(x)
        unary = self.initial(x)
        m = self.roll(unary, unary.new_zeros((n,4,729)), 4)
        early = self.logits(unary,m)
        prob = early.softmax(-1)
        values,digs = prob.topk(2,dim=-1)
        score = (values.sum(-1)*values[:,:,1]).masked_fill(x!=0,-1)
        cell = score.argmax(1)
        ix = torch.arange(n,device=x.device)
        digits = digs[ix,cell]
        priors = values[ix,cell]
        # No target is passed to the selector, branch executor, verifier or merge.
        if mode == "serial":
            midpoint = self.roll(unary,m,6)
            msgs = midpoint[:,None].expand(-1,2,-1,-1)
            world = unary[:,None].expand(-1,2,-1).reshape(-1,729)
        else:
            world = unary[:,None].repeat(1,2,1).reshape(n,2,81,9)
            if control != "no_clamp":
                world[ix[:,None],torch.arange(2,device=x.device),cell[:,None]] = 8*(2*F.one_hot(digits,9).float()-1)
            world = world.reshape(-1,729)
            msgs = self.roll(world,m.repeat_interleave(2,dim=0),3).reshape(n,2,4,729)
        branch = self.logits(world,msgs.reshape(-1,4,729)).reshape(n,2,81,9)
        p = branch.softmax(-1)
        top = p.amax(-1)
        # Statistics use full board/posterior only; symmetry of the two hypothesis roles is exact.
        blanks = (x==0)[:,None]
        frac = blanks.sum(-1).clamp_min(1)
        topavg = (top*blanks).sum(-1)/frac
        ent = (-(p*p.clamp_min(1e-8).log()).sum(-1)*blanks).sum(-1)/frac
        feats = torch.stack((priors, topavg, ent, top.masked_fill(~blanks,1).amin(-1),msgs.abs().mean((2,3))),dim=-1)
        viability = self.verify(feats).squeeze(-1) + priors.clamp_min(1e-6).log()
        weights = viability.softmax(dim=1)
        if mode == "serial":
            mixed = midpoint
        elif control == "selected":
            mixed = msgs[ix,viability.argmax(1)]
        else:
            mixed = (weights[:,:,None,None]*msgs).sum(1)
        final = self.logits(unary,self.roll(unary,mixed,4))
        return dict(final=final,early=early,branch=branch,cell=cell,digits=digits,viability=viability,
                    selected=branch[ix,viability.argmax(1)],pool=(weights[:,:,None,None]*p).sum(1))


def loss(model, x, y, mode):
    out = model(x,mode)
    blank = x==0
    pivot_y = y.gather(1,out["cell"][:,None])
    good = out["digits"] == pivot_y
    mask = blank.clone()
    mask.scatter_(1,out["cell"][:,None],False)
    positive_cells = good[:,:,None] & mask[:,None]
    branch_ce = F.cross_entropy(out["branch"].reshape(-1,9),y[:,None].expand(-1,2,-1).reshape(-1),reduction="none").reshape(-1,2,81)
    positive_loss = (branch_ce*positive_cells).sum() / positive_cells.sum().clamp_min(1)
    return (F.cross_entropy(out["final"][blank],y[blank]) + .25*F.cross_entropy(out["early"][blank],y[blank])
            + .25*positive_loss + .2*F.binary_cross_entropy_with_logits(out["viability"],good.float()))


@torch.no_grad()
def train_accuracy(net, data, mode):
    x,y = (v[:128] for v in data)
    right = 0
    for a,b in zip(x.split(16),y.split(16)):
        right += ((net(a,mode)["final"].argmax(-1)==b)&(a==0)).sum().item()
    return right/(x==0).sum().item()


def advance(state, train, stop):
    x,y=train
    begin=time.perf_counter()
    for t in range(state["step"]+1,stop+1):
        i=torch.randint(len(x),(8,),generator=state["rng"])
        obj=loss(state["net"],x[i],y[i],state["mode"])
        assert torch.isfinite(obj)
        state["opt"].zero_grad()
        obj.backward()
        if t==1:
            state["grad"]={k:float(v.grad.norm()) for k,v in state["net"].named_parameters()}
            assert min(state["grad"].values())>0
        torch.nn.utils.clip_grad_norm_(state["net"].parameters(),3)
        state["opt"].step()
        if t in (128,256,384,512):
            state["curve"].append(dict(step=t,blank_train=train_accuracy(state["net"],train,state["mode"]),last_batch_loss=float(obj.detach())))
    state["step"]=stop
    state["seconds"]+=time.perf_counter()-begin
    print("trained",state["mode"],state["seed"],stop,flush=True)


@torch.no_grad()
def evaluate(s, data, keys):
    net, mode = s["net"], s["mode"]
    x,y=data
    rows=[]
    for start in range(0,len(x),16):
        a,b=x[start:start+16],y[start:start+16]
        out=net(a,mode)
        variants={k:out[k] for k in ("final","pool","selected")}
        variants["first_branch"]=out["branch"][:,0]
        variants["second_branch"]=out["branch"][:,1]
        if mode=="case":
            variants["no_clamp"]=net(a,mode,"no_clamp")["final"]
            variants["continued_selected"]=net(a,mode,"selected")["final"]
        mistakes={k:(v.argmax(-1)!=b).sum(1).tolist() for k,v in variants.items()}
        for j,identifier in enumerate(keys[start:start+len(a)]):
            rows.append(dict(id=identifier,seed=s["seed"],mode=mode,pivot=int(out["cell"][j]),
                             top2_correct=int((out["digits"][j]==b[j,out["cell"][j]]).any()),
                             blank=int((a[j]==0).sum()),blank_errors=int(((out["final"][j].argmax(-1)!=b[j])&(a[j]==0)).sum()),
                             **{k:v[j] for k,v in mistakes.items()}))
    return rows


@torch.no_grad()
def timings(s,x):
    result={}
    for b in (1,16):
        net=s["net"]
        for _ in range(2):
            net(x[:b],s["mode"])
        if x.is_cuda: torch.cuda.synchronize()
        ticks=[]
        for _ in range(9):
            begin=time.perf_counter()
            net(x[:b],s["mode"])
            if x.is_cuda: torch.cuda.synchronize()
            ticks.append(1000*(time.perf_counter()-begin))
        result[b]=float(np.median(ticks))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","cohort","prior","out","weights"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",default="cpu",choices=["cpu","cuda"])
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for folder in (args.out,args.weights): folder.mkdir(parents=True,exist_ok=True)
    train,dev,keys,meta=split_data(args.data,args.cohort,args.prior)
    (args.out/"split.json").write_text(json.dumps(meta,indent=1)+"\n")
    train,dev=tuple(v.to(args.device) for v in train),tuple(v.to(args.device) for v in dev)
    states=[]
    for seed in SEEDS:
        for mode in ("case","serial"):
            torch.manual_seed(seed)
            net=Engine().to(args.device)
            s=dict(seed=seed,mode=mode,net=net,opt=torch.optim.Adam(net.parameters(),lr=.01),
                   rng=torch.Generator().manual_seed(seed+2781),step=0,seconds=0,curve=[])
            states.append(s)
            advance(s,train,256)
    extended=any(s["curve"][1]["blank_train"]-s["curve"][0]["blank_train"]>=.02 for s in states)
    if extended:
        for s in states: advance(s,train,512)
    all_rows,runs=[],[]
    for s in states:
        rows=evaluate(s,dev,keys)
        all_rows.extend(rows)
        file=args.weights/f'{s["mode"]}-{s["seed"]}.pt'
        torch.save(s["net"].state_dict(),file)
        result={k:s[k] for k in ("mode","seed","step","seconds","curve","grad")}
        result.update(timing_ms=timings(s,dev[0]),weights_sha256=sha(file.read_bytes()),
                      exact={k:sum(r[k]==0 for r in rows) for k in ("final","pool","selected","first_branch","second_branch","no_clamp","continued_selected") if k in rows[0]},
                      blank_accuracy=1-sum(r["blank_errors"] for r in rows)/sum(r["blank"] for r in rows))
        runs.append(result)
    with (args.out/"rows.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    diffs=[]
    pairs=[]
    for seed in SEEDS:
        a,b=(np.array([r["final"]==0 for r in all_rows if r["seed"]==seed and r["mode"]==m]) for m in ("case","serial"))
        diffs.append(a.astype(float)-b)
        pairs.append(dict(seed=seed,gains=int((a&~b).sum()),losses=int((b&~a).sum())))
    paired=np.mean(diffs,axis=0)
    boot=np.random.default_rng(5421).choice(paired,(5000,len(paired))).mean(1)
    metrics=dict(extended=extended,parameters=sum(p.numel() for p in states[0]["net"].parameters()),
                 source_sha256=sha(Path(__file__).read_bytes()),protocol_sha256=sha((HERE/"PROTOCOL.md").read_bytes()),
                 base=subprocess.check_output(["git","rev-parse","HEAD"],cwd=HERE,text=True).strip(),
                 torch=str(torch.__version__),numpy=np.__version__,platform=platform.platform(),device=args.device,
                 threads=torch.get_num_threads(),peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 delta=float(paired.mean()),interval=np.quantile(boot,[.025,.975]).tolist(),pairs=pairs,runs=runs)
    (args.out/"summary.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps({k:metrics[k] for k in ("delta","interval","pairs")}),flush=True)


if __name__=="__main__":
    main()
