"""Fit frozen-solver residuals in native probability units, then score a separate archive."""
import argparse
import gzip
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .relation_fit import SEEDS, ce, latency, read, sha
from .relations import AnchorReviser

HERE=Path(__file__).resolve().parent


def log_stable(z):
    # Both log1p arguments are nonnegative, including on the unselected branch.
    return torch.where(z>=0,torch.log1p(z.clamp_min(0)),-torch.log1p((-z).clamp_min(0)))


class TemporalCorrector(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(20,32),nn.Tanh(),nn.Linear(32,1,bias=False))
        nn.init.normal_(self.net[-1].weight,std=.02/32**.5)

    def forward(self,v,x):
        b,t,n,k=v.shape
        if (t,n,k)!=(5,81,11):
            raise ValueError("Direct corrector expects five native Sudoku snapshots")
        digit=v[...,2:]
        lp=digit.log_softmax(-1)
        p=lp.exp()
        entropy=-(lp*p).sum(-1)/np.log(9)
        e=entropy[:,:,:,None].expand_as(lp)
        end=p[:,-1].reshape(b,9,9,9)
        def broadcast(a):
            return a.expand_as(end).reshape(b,81,9)
        row=broadcast(end.mean(2,keepdim=True))
        col=broadcast(end.mean(1,keepdim=True))
        boxes=end.reshape(b,3,3,3,3,9)
        box=boxes.mean((2,4),keepdim=True).expand_as(boxes).reshape(b,81,9)
        obs=(x[:,:,None]==torch.arange(2,11,device=x.device)).float()
        blank=x.eq(1).float()[:,:,None].expand_as(obs)
        features=torch.cat((lp.permute(0,2,3,1),p.permute(0,2,3,1),e.permute(0,2,3,1),
                            torch.stack((row,col,box,obs,blank),-1)),-1)
        return dict(logits=digit[:,-1]+self.net(features).squeeze(-1))


def make(arm):
    return TemporalCorrector() if arm=="cheap" else AnchorReviser(arm)


@torch.no_grad()
def predict(model,data,mode="aligned"):
    model.eval()
    v,x,y,_=data
    preds=[];loss=0.;mass=0
    for i in range(0,len(x),8):
        indices=torch.arange(i,min(i+8,len(x)))
        n=len(indices)
        if mode=="donor":
            indices=torch.cat((indices,(indices+1)%len(x)))
            donors=torch.arange(n,2*n).repeat(2)
        else:
            donors=None
        if isinstance(model,TemporalCorrector):
            if mode!="aligned":raise ValueError(mode)
            result=model(v[indices],x[indices])
        else:
            result=model(v[indices],x[indices],intervention=mode,donor_index=donors)
        score=result["logits"][:n]
        weight=int((x[i:i+n]==1).sum())
        loss+=float(ce(score,y[i:i+n],x[i:i+n]))*weight
        mass+=weight
        preds.append(score.argmax(-1))
    preds=torch.cat(preds)
    return preds,dict(exact=int((preds==y).all(1).sum()),blank_ce=loss/mass)


def train(seed,arm,data,work):
    model=make(arm)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    v,x,y,_=data["fit"]
    order=torch.randint(len(x),(256,8),generator=torch.Generator().manual_seed(seed+13861))
    best_key=None;curve=[];recent=[];first={};start=time.perf_counter()
    for step in range(257):
        if step:
            idx=order[step-1]
            model.train()
            out=model(v[idx],x[idx])["logits"]
            obj=ce(out,y[idx],x[idx])
            optimizer.zero_grad(set_to_none=True);obj.backward()
            if step==1:
                first={n:None if p.grad is None else float(p.grad.norm()) for n,p in model.named_parameters()}
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step();recent.append(float(obj.detach()))
        if step%64==0:
            _,stat=predict(model,data["cal"])
            key=(stat["exact"],-stat["blank_ce"])
            curve.append(dict(step=step,train_ce=float(np.mean(recent)) if recent else None,**stat))
            recent.clear()
            if best_key is None or key>best_key:
                best_key=key;chosen=step
                best={n:p.detach().clone() for n,p in model.state_dict().items()}
    file=work/f"scaled-{arm}-{seed}.pt"
    torch.save(best,file)
    print(arm,seed,"calibration",chosen,best_key,flush=True)
    return dict(seed=seed,arm=arm,chosen_step=chosen,curve=curve,gradient_norms=first,
                checkpoint_sha=sha(file),seconds=time.perf_counter()-start,
                order_sha=hashlib.sha256(order.numpy().tobytes()).hexdigest(),
                parameters=sum(p.numel() for p in model.parameters()))


def fit_all(args):
    old,extraction=read(args.archives)
    # read() verifies the original three source files; no earlier development
    # observations are used here, and the new archive is not opened by this command.
    train_data={k:(log_stable(v),x,y,ids) for k,(v,x,y,ids) in old.items() if k in ("fit","cal")}
    args.work.mkdir(parents=True,exist_ok=True)
    fits=[]
    for seed in SEEDS:
        for arm in ("relation","unary","cheap"):
            torch.manual_seed(seed)
            fits.append(train(seed,arm,train_data,args.work))
    record=dict(fits=fits,extraction=extraction,protocol_sha=sha(HERE/"RELATIONS-REPLICATION.md"),
        source_sha=sha(Path(__file__)),model_sha=sha(HERE/"relations.py"),torch=str(torch.__version__),platform=platform.platform())
    (args.work/"scaled-fit.json").write_text(json.dumps(record,indent=2)+"\n")


def evaluate(args):
    frozen=json.loads((args.work/"scaled-fit.json").read_text())
    assert frozen["protocol_sha"]==sha(HERE/"RELATIONS-REPLICATION.md")
    assert frozen["source_sha"]==sha(Path(__file__)) and frozen["model_sha"]==sha(HERE/"relations.py")
    old,_=read(args.archives)
    if args.replication_sha and sha(args.replication)!=args.replication_sha:
        raise ValueError("Replication archive SHA mismatch")
    with np.load(args.replication,allow_pickle=False) as r:
        raw=torch.from_numpy(r["logits"].copy()).float()
        x=torch.from_numpy(r["x"].copy()).long()
        y=torch.from_numpy(r["y"].copy()).long()-2
        ids=r["ids"].tolist()
        extra={}
        for key in ("native16_exact","exact16","native16","native16_pred","pred16"):
            if key in r: extra[key]=r[key].copy()
    assert len(set(ids))==256 and not set(ids)&set(i for _,_,_,ix in old.values() for i in ix)
    assert raw.shape==(256,5,81,11) and torch.isfinite(raw).all() and x.shape==y.shape==(256,81)
    assert y.min()>=0 and y.max()<=8 and x.min()>=1 and x.max()<=10 and ((x==1)|(x==y+2)).all()
    v=log_stable(raw)
    data=(v,x,y,ids)
    rows=[dict(id=i,blanks=int((q==1).sum()),policies={}) for i,q in zip(ids,x)]
    native=raw[:,-1].argmax(-1)-2
    def record(key,pred,aligned=None):
        for j,(q,t,z) in enumerate(zip(x,y,pred)):
            ok=(t==z)
            rows[j]["policies"][key]=dict(exact=bool(ok.all()),cells_correct=int(ok.sum()),
                blanks_correct=int((ok&(q==1)).sum()),changed_vs_native=int((z!=native[j]).sum()))
            if aligned is not None:
                rows[j]["policies"][key]["changed_vs_aligned"]=int((aligned[j]!=z).sum())
    record("native8",native)
    record("native8_digits",raw[:,-1,:,2:].argmax(-1))
    record("stable_mean",v.softmax(-1).mean(1).argmax(-1)-2)
    for key,values in extra.items():
        if values.shape==(256,):
            assert set(np.unique(values)).issubset({0,1})
            for row,flag in zip(rows,values):row["policies"]["native16"]=dict(exact=bool(flag))
        elif values.shape==(256,81):
            # Extraction helper stores native token indices, including special tokens.
            record("native16",torch.from_numpy(values.astype('int64'))-2)
    start=time.perf_counter()
    for f in frozen["fits"]:
        arm,seed=f["arm"],f["seed"]
        model=make(arm);path=args.work/f"scaled-{arm}-{seed}.pt"
        assert sha(path)==f["checkpoint_sha"]
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        pred,metrics=predict(model,data);record(f"{arm}-{seed}",pred)
        f["eval"]=metrics;f["batch_latency_ms"]=latency(model,data,torch.device("cpu"))
        if arm=="relation":
            for mode in ("zero","zero_last","donor"):
                alt,_=predict(model,data,mode)
                record(f"{mode}-{seed}",alt,pred)
    def array(key):return np.array([r["policies"][key]["exact"] for r in rows],int)
    a=np.stack([array(f"relation-{s}") for s in SEEDS]);deltas={}
    index=np.random.default_rng(9101).integers(256,size=(5000,256))
    rivals=["unary","cheap","native8","stable_mean","zero","donor"]
    if "native16" in rows[0]["policies"]:rivals.append("native16")
    for r in rivals:
        b=np.stack([array(r) if r in ("native8","native16","stable_mean") else array(f"{r}-{s}") for s in SEEDS])
        d=a-b
        deltas[r]=dict(mean=float(d.mean()),by_seed=d.mean(1).tolist(),gains=(d>0).sum(1).tolist(),
                       losses=(d<0).sum(1).tolist(),interval=np.quantile(d.mean(0)[index].mean(1),[.025,.975]).tolist())
    win=all(deltas[k]["mean"]>=.02 and min(deltas[k]["by_seed"])>0 and deltas[k]["interval"][0]>0
            for k in ("unary","cheap","native8"))
    summary=dict(counts={k:int(array(k).sum()) for k in rows[0]["policies"]},comparisons=deltas,
        performance_gate=win,aligned_minus_zero_gate=deltas["zero"]["interval"][0]>0)
    output=args.out/"relation-replication-rows.json.gz";args.out.mkdir(parents=True,exist_ok=True)
    output.write_bytes(gzip.compress(json.dumps(rows,separators=(",",":")).encode(),mtime=0))
    frozen.update(summary=summary,score_seconds=time.perf_counter()-start,threads=args.threads,
        replication_sha=sha(args.replication),readout16_keys=list(extra),fit_lock_sha=sha(args.work/"scaled-fit.json"),
        ledger_sha=sha(output))
    (args.out/"relation-replication-summary.json").write_text(json.dumps(frozen,indent=2)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("fit","evaluate"))
    for k in ("archives","work","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--replication",type=Path)
    p.add_argument("--replication-sha")
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args();torch.set_num_threads(args.threads)
    if args.action=="fit":fit_all(args)
    elif args.replication is None:p.error("Evaluation requires the replication archive")
    else:evaluate(args)
