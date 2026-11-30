"""One legal clue request per certified two-world parent. Keep protected grids out of reports."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.parallel_hypotheses_worlds.native import State, batch_for, load_adapter, sha, steps
from run_trm_hypothesis_pilot import hypothesis_choices


HERE = Path(__file__).resolve().parent
WORLD = HERE.parent / "parallel_hypotheses_worlds"
SEEDS = (17, 43, 107)
HEADS = ("hypothesis", "serial", "ensemble", "no_disagreement")
WEIGHT_SHA = "533999676a1d44bdb84205461b55ecf1719f238cad2c2af699de78128e3dbf7f"


def features(p, q):
    """Both inputs use canonical digit order. Only the last four features measure agreement."""
    def entropy(p):
        return -(p * p.clamp_min(1e-12).log()).sum(-1)
    def stats(p):
        top = p.topk(2, dim=-1).values
        return torch.stack((entropy(p),top[...,0]-top[...,1],top[...,0]),dim=-1)
    a,b=stats(p),stats(q)
    agreement=torch.stack((.5*(p-q).abs().sum(-1), entropy((p+q)*.5)-.5*(entropy(p)+entropy(q)),
                           (p.argmax(-1)!=q.argmax(-1)).float(),(p*q).sum(-1)),dim=-1)
    return torch.cat((torch.minimum(a,b),torch.maximum(a,b),agreement),dim=-1)


def shift_tokens(x):
    return torch.where(x>=2,(x-2+1)%9+2,x)


def digit_probs(logits):
    return logits[...,2:11].float().softmax(-1)


def sync(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def extract(adapter, x, device, batch_size, reset_only=False):
    """Input tensor is observed clues only; the parent ID, certificates, pivots and labels are absent."""
    bank={head:[] for head in HEADS[:3]}
    pivots=[]
    ticks={k:0. for k in bank}
    def timed(fn,key):
        sync(device)
        start=time.perf_counter()
        out=fn()
        sync(device)
        ticks[key]+=time.perf_counter()-start
        return out
    for chunk in x.split(batch_size):
        a=chunk.to(device)
        b=batch_for(a)
        def hypothesize():
            warm,logits=steps(adapter,adapter.initial(b),b,8)
            cell,digits=hypothesis_choices(a,logits)
            pair=a.repeat_interleave(2,0)
            pair[torch.arange(len(pair),device=device),cell.repeat_interleave(2)]=digits.reshape(-1)
            fork=State(warm.z_H.repeat_interleave(2,0),warm.z_L.repeat_interleave(2,0))
            conditioned = batch_for(pair)
            if reset_only:
                fork = State(adapter.initial(conditioned).z_H, fork.z_L)
            _,z=steps(adapter,fork,conditioned,8)
            p,q=digit_probs(z).reshape(len(a),2,81,9).unbind(1)
            return features(p,q).cpu(),cell.cpu()
        f,c=timed(hypothesize,"hypothesis")
        bank["hypothesis"].append(f)
        pivots.append(c)
        if reset_only:
            continue
        def serial():
            st,p=steps(adapter,adapter.initial(b),b,12)
            _,q=steps(adapter,st,b,12)
            return features(digit_probs(p),digit_probs(q)).cpu()
        bank["serial"].append(timed(serial,"serial"))
        def ensemble():
            joined=batch_for(torch.cat((a,shift_tokens(a))))
            _,z=steps(adapter,adapter.initial(joined),joined,12)
            p,shifted=digit_probs(z).split(len(a))
            canon=shifted.index_select(-1,(torch.arange(9,device=device)+1)%9)
            return features(p,canon).cpu()
        bank["ensemble"].append(timed(ensemble,"ensemble"))
    return {k:torch.cat(t) for k,t in bank.items() if t},torch.cat(pivots),ticks


class Scorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp=nn.Sequential(nn.Linear(10,16),nn.GELU(),nn.Linear(16,1))

    def forward(self, x):
        return self.mlp(x).squeeze(-1)


def head_input(bank, name):
    if name!="no_disagreement":
        return bank[name]
    x=bank["hypothesis"].clone()
    x[:,:,6:]=0
    return x


def score_choice(head,x,blank):
    return head(x).masked_fill(~blank,-torch.inf).argmax(1)


def advance(s,features,blank,changed,stop):
    x=head_input(features,s["arm"])
    start=time.perf_counter()
    for step in range(s["step"]+1,stop+1):
        ix=torch.randint(len(x),(16,),generator=s["rng"])
        logits=s["head"](x[ix])
        pos=changed[ix] & blank[ix]
        neg=~changed[ix] & blank[ix]
        assert pos.any(1).all() and neg.any(1).all()
        obj=.5*((F.softplus(-logits)*pos).sum(1)/pos.sum(1)+(F.softplus(logits)*neg).sum(1)/neg.sum(1)).mean()
        s["opt"].zero_grad()
        obj.backward()
        if step==1: s["gradient_norm"]=float(sum(t.grad.square().sum() for t in s["head"].parameters()).sqrt())
        s["opt"].step()
        if step in (128,256,384,512):
            with torch.no_grad():
                query=score_choice(s["head"],x,blank)
                acc=changed[torch.arange(len(x)),query].float().mean().item()
            s["curve"].append(dict(step=step,train_informative=acc,loss=obj.item()))
    s["step"]=stop
    s["seconds"]+=time.perf_counter()-start


def permute_agreement(x,blank):
    altered=x.clone()
    for j,mask in enumerate(blank):
        cells=mask.nonzero().flatten()
        altered[j,cells,6:]=x[j,cells.roll(1),6:]
    return altered


def records(data,manifest):
    assert sha(data)==json.loads(manifest.read_text())["pairs_sha256"]
    rows=json.loads(data.read_text())
    ids=[r["id"] for r in rows]
    assert len(ids)==len(set(ids))
    return rows,ids


def inputs_only(rows):
    return torch.tensor([r["board"] for r in rows])+1


def oracle_worlds(rows):
    return torch.tensor([r["solutions"] for r in rows])+1


@torch.inference_mode()
def answer(adapter,x,truth,queries,device,batch_size):
    """After all queries are fixed, isolate the one answer supplied to each native call."""
    keys=sorted({(j,int(cell)) for q in queries.values() for j,cell in enumerate(q)})
    computed={}
    start=time.perf_counter()
    for offset in range(0,len(keys),batch_size):
        block=keys[offset:offset+batch_size]
        ii,cc=torch.tensor(block).T
        assert (x[ii,cc]==1).all()
        reply=truth[ii,:,cc]
        revealed=x[ii,None,:].expand(-1,2,-1).clone()
        revealed.scatter_(2,cc[:,None,None].expand(-1,2,1),reply[:,:,None])
        assert (revealed.ne(x[ii,None,:]).sum(-1)==1).all()
        b=batch_for(revealed.reshape(-1,81).to(device))
        _,z=steps(adapter,adapter.initial(b),b,12)
        correct=z.argmax(-1).cpu().reshape(-1,2,81).eq(truth[ii]).all(2)
        computed.update({key:v for key,v in zip(block,correct.tolist())})
    return computed,time.perf_counter()-start


def main():
    ap=argparse.ArgumentParser()
    for name in ("training","data","weights","config","run"):
        ap.add_argument("--"+name,required=True,type=Path)
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--batch-size",type=int,default=8)
    args=ap.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(8715)
    device=torch.device(args.device)
    assert sha(args.weights)==WEIGHT_SHA
    train,tid=records(args.training,WORLD/"training-manifest.json")
    dev,did=records(args.data,WORLD/"manifest.json")
    assert len(train)==256 and len(dev)==158 and not set(tid)&set(did)
    xtrain,xd=inputs_only(train),inputs_only(dev)
    assert not set(map(tuple,xtrain.tolist()))&set(map(tuple,xd.tolist()))
    adapter=load_adapter(args.weights,args.config,device)
    start=time.perf_counter()
    args.run.mkdir(exist_ok=True,parents=True)
    ftrain,_,ttrain=extract(adapter,xtrain,device,args.batch_size)
    fdev,pivot,tdev=extract(adapter,xd,device,args.batch_size)
    print("Frozen clue-only features complete",flush=True)
    # Clone outside inference_mode for autograd's saved tensors.
    ftrain={k:v.clone() for k,v in ftrain.items()}
    ytrain=oracle_worlds(train)
    changed=ytrain[:,0]!=ytrain[:,1]
    blank=xtrain==1
    devblank=xd==1
    assert not (changed & ~blank).any()
    states=[]
    for seed in SEEDS:
        for arm in HEADS:
            torch.manual_seed(seed)
            h=Scorer()
            s=dict(arm=arm,seed=seed,head=h,opt=torch.optim.AdamW(h.parameters(),lr=.003),
                   rng=torch.Generator().manual_seed(seed+9841),step=0,seconds=0.,curve=[])
            states.append(s)
            advance(s,ftrain,blank,changed,256)
    extended=any(s["curve"][1]["train_informative"]-s["curve"][0]["train_informative"]>=.02 for s in states)
    if extended:
        for s in states: advance(s,ftrain,blank,changed,512)
    # Commit to decisions first. No function choosing cells has access to either development solution.
    random_rng=np.random.default_rng(92917)
    random_query=torch.tensor([int(random_rng.choice(np.flatnonzero(m.numpy()))) for m in devblank])
    queries={"random":random_query,"initial_pivot":pivot}
    with torch.no_grad():
        for s in states:
            seed,arm=s["seed"],s["arm"]
            q=score_choice(s["head"],head_input(fdev,arm),devblank)
            queries[f"{arm}-{seed}"]=q
            eligible=devblank.clone()
            eligible[torch.arange(len(eligible)),pivot]=False
            queries[f"offpivot-{arm}-{seed}"]=score_choice(s["head"],head_input(fdev,arm),eligible)
            if arm=="hypothesis":
                altered=permute_agreement(fdev[arm],devblank)
                queries[f"misaligned-{seed}"]=score_choice(s["head"],altered,devblank)
    query_manifest={k:v.tolist() for k,v in queries.items()}
    queries_bytes=json.dumps(query_manifest,sort_keys=True).encode()
    (args.run/"queries.json").write_bytes(queries_bytes)
    truth=oracle_worlds(dev)
    mask=truth[:,0]!=truth[:,1]
    assert not (mask & ~devblank).any()
    answers,tanswer=answer(adapter,xd,truth,queries,device,args.batch_size)
    result=[]
    for j,k in enumerate(did):
        policies={}
        for name,q in query_manifest.items():
            cell=q[j]
            policies[name]=dict(cell=cell,informative=bool(mask[j,cell]),exact=answers[(j,cell)])
        result.append(dict(id=k,differences=int(mask[j].sum()),blanks=int(devblank[j].sum()),policies=policies))
    curves=[{k:s[k] for k in ("arm","seed","seconds","step","gradient_norm","curve")} for s in states]
    torch.save({f'{s["arm"]}-{s["seed"]}':s["head"].state_dict() for s in states},args.run/"heads.pt")
    meta=dict(rows=result,training=curves,extended=extended,parameters=sum(p.numel() for p in states[0]["head"].parameters()),
              device=torch.cuda.get_device_name(device) if device.type=="cuda" else str(device),
              peak_allocated=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
              batch_size=args.batch_size,torch=str(torch.__version__),platform=platform.platform(),numpy=np.__version__,
              total_seconds=time.perf_counter()-start,feature_train_seconds=ttrain,feature_dev_seconds=tdev,answer_seconds=tanswer,
              actual_distinct_parent_queries=len(answers),source_sha=sha(Path(__file__)),protocol_sha=sha(HERE/"PROTOCOL.md"),
              weights_sha=sha(args.weights),config_sha=sha(args.config),train_sha=sha(args.training),dev_sha=sha(args.data),
              decisions_sha=hashlib.sha256(queries_bytes).hexdigest(),heads_sha=sha(args.run/"heads.pt"))
    (args.run/"result.json").write_text(json.dumps(meta,separators=(",",":"))+"\n")
    print("Completed acquisition and both-world completions",flush=True)


if __name__=="__main__":
    main()
