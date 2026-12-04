"""Fit and audit paired learned residuals over frozen native Sudoku score traces."""
import argparse
import gzip
import hashlib
import json
import platform
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch
import torch.nn.functional as F

from .relations import AnchorReviser

HERE=Path(__file__).resolve().parent
SEEDS=(17,43,107)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(root):
    extraction=json.loads((root/"extraction.json").read_text())
    assert extraction["macros"]==[1,2,4,6,8]
    data={}
    all_ids=[]
    for split,n in (("fit",768),("cal",128),("dev",256)):
        path=root/(split+".npz")
        assert sha(path)==extraction["files"][split]
        with np.load(path,allow_pickle=False) as d:
            v=torch.from_numpy(d["logits"].copy()).float()
            x=torch.from_numpy(d["x"].copy()).long()
            y=torch.from_numpy(d["y"].copy()).long()
            ids=d["ids"].tolist()
        assert len(ids)==n and v.shape==(n,5,81,11) and x.shape==y.shape==(n,81)
        assert torch.isfinite(v).all() and x.min()>=1 and x.max()<=10 and y.min()>=2 and y.max()<=10
        assert torch.all((x==1)|(x==y)) and torch.all((x==1).any(1))
        all_ids.extend(ids)
        data[split]=(v,x,y-2,ids)
    assert len(set(all_ids))==len(all_ids)
    return data,extraction


def ce(scores,y,x):
    losses=F.cross_entropy(scores.transpose(1,2),y,reduction="none")
    return losses.masked_select(x==1).mean()


@torch.no_grad()
def predict(model,data,device,mode="aligned"):
    v,x,y,_=data
    answer=[];diagnostics=[];loss=0.;mass=0
    model.eval()
    for i in range(0,len(x),8):
        idx=torch.arange(i,min(i+8,len(x)))
        n=len(idx)
        if mode=="donor":
            idx=torch.cat((idx,(idx+1)%len(x)))
            donors=torch.cat((torch.arange(n,2*n),torch.arange(n,2*n))).to(device)
        else:
            donors=None
        out=model(v[idx].to(device),x[idx].to(device),intervention=mode,donor_index=donors)
        scores=out["logits"][:n].cpu()
        xi=x[i:i+n]
        ni=int((xi==1).sum())
        loss+=float(ce(scores,y[i:i+n],xi))*ni
        mass+=ni
        answer.append(scores.argmax(-1))
        a=out["addresses"][:n].cpu()
        eff=1/a.square().sum(1)
        prob=out["anchor_beliefs"][:n].cpu()
        diagnostics.extend(dict(mean_effective_anchor_cells=float(e.mean()),
            max_anchor_probability=float(pr.amax(-1).mean()),
            mean_abs_relation_read=float(h.abs().mean()),
            max_abs_relation_read=float(h.abs().max()),
            mean_abs_residual=float(r.abs().mean()))
            for e,pr,h,r in zip(eff,prob,out["relation_response"][:n].cpu(),out["residual"][:n].cpu()))
    result=torch.cat(answer)
    return result,dict(exact=int((result==y).all(1).sum()),blank_ce=loss/mass),diagnostics


def fit_one(arm,seed,train,cal,device,storage):
    torch.manual_seed(seed)
    model=AnchorReviser(arm).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    v,x,y,_=train
    order=torch.randint(len(x),(256,8),generator=torch.Generator().manual_seed(seed+13861))
    best=None;best_key=None;history=[];recent=[];grad={};start=time.perf_counter()
    for step in range(257):
        if step:
            idx=order[step-1]
            model.train()
            xx=x[idx].to(device)
            out=model(v[idx].to(device),xx)
            loss=ce(out["logits"],y[idx].to(device),xx)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if step==1:
                grad={k:(float(p.grad.norm()) if p.grad is not None else None) for k,p in model.named_parameters()}
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            recent.append(float(loss.detach()))
        if step%64==0:
            _,metrics,_=predict(model,cal,device)
            history.append(dict(step=step,train_ce=float(np.mean(recent)) if recent else None,**metrics))
            key=(metrics["exact"],-metrics["blank_ce"])
            if best_key is None or key>best_key:
                best_key=key;best_step=step;best={k:p.detach().clone().cpu() for k,p in model.state_dict().items()}
            recent.clear()
    model.load_state_dict(best)
    path=storage/f"{arm}-{seed}.pt"
    torch.save(best,path)
    print(arm,seed,"selected",best_step,best_key,"seconds",round(time.perf_counter()-start,1),flush=True)
    return model,dict(arm=arm,seed=seed,chosen_step=best_step,history=history,first_gradients=grad,
                      fit_seconds=time.perf_counter()-start,params=sum(p.numel() for p in model.parameters()),
                      order_sha=hashlib.sha256(order.numpy().tobytes()).hexdigest(),checkpoint_sha=sha(path))


@torch.no_grad()
def latency(model,dev,device):
    v,x=dev[:2]
    out={}
    for count in (1,8):
        vv=v[:count].to(device);xx=x[:count].to(device)
        def sync():
            if device.type=="mps": torch.mps.synchronize()
        for _ in range(4):
            model(vv,xx)
        times=[]
        for _ in range(15):
            sync();start=time.perf_counter();model(vv,xx);sync();times.append((time.perf_counter()-start)*1000)
        out[str(count)]=median(times)
    return out


def summarize(rows):
    def exact(k):
        return np.array([r["policies"][k]["exact"] for r in rows],int)
    def diff(rival):
        a=np.stack([exact(f"relation-{s}") for s in SEEDS])
        b=np.stack([exact(rival.format(s=s)) for s in SEEDS])
        d=a-b;index=np.random.default_rng(9101).integers(len(rows),size=(5000,len(rows)))
        return dict(by_seed=d.mean(1).tolist(),gains=(d>0).sum(1).tolist(),losses=(d<0).sum(1).tolist(),
                    mean=float(d.mean()),interval=np.quantile(d.mean(0)[index].mean(1),[.025,.975]).tolist())
    by_rival={k:diff(v) for k,v in (("unary","unary-{s}"),("native8","native8"),("zero","zero-{s}"),
        ("donor","donor-{s}"),("stable_mean","stable_mean"),("softmax_mean","softmax_mean"))}
    win=all(by_rival[k]["mean"]>=.02 and min(by_rival[k]["by_seed"])>0 and by_rival[k]["interval"][0]>0
            for k in ("native8","unary"))
    return dict(performance_gate=win,aligned_minus_zero_gate=by_rival["zero"]["interval"][0]>0,
                comparisons=by_rival,counts={k:int(exact(k).sum()) for k in rows[0]["policies"]})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("archives","out","weights"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","mps"),default="cpu")
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    device=torch.device(args.device)
    data,extraction=read(args.archives)
    args.weights.mkdir(parents=True,exist_ok=True);args.out.mkdir(parents=True,exist_ok=True)
    states=[];start=time.perf_counter()
    for seed in SEEDS:
        for arm in ("relation","unary"):
            states.append(fit_one(arm,seed,data["fit"],data["cal"],device,args.weights))
    v,x,y,ids=data["dev"]
    rows=[dict(id=ident,n_blanks=int((inp==1).sum()),policies={},diagnostics={}) for ident,inp in zip(ids,x)]
    def record(name,pred):
        for r,a,target,observed in zip(rows,pred,y,x):
            ok=a==target
            r["policies"][name]=dict(exact=bool(ok.all()),cells_correct=int(ok.sum()),
                                      blanks_correct=int((ok & (observed==1)).sum()))
    record("native8",v[:,-1].argmax(-1)-2)
    record("native8_digits",v[:,-1,:,2:].argmax(-1))
    stable=torch.where(v>=0,1+v,1/(1-v).clamp_min(1e-12))
    record("stable_mean",(stable/stable.sum(-1,keepdim=True)).mean(1).argmax(-1)-2)
    record("softmax_mean",v[...,2:].softmax(-1).mean(1).argmax(-1))
    for model,stats in states:
        seed=stats["seed"];arm=stats["arm"]
        aligned,_,diags=predict(model,data["dev"],device)
        key=f"{arm}-{seed}"
        record(key,aligned)
        for r,d in zip(rows,diags):r["diagnostics"][key]=d
        stats["batch_latency_ms"]=latency(model,data["dev"],device)
        if arm=="relation":
            for mode in ("zero","zero_last","donor"):
                other,_,_=predict(model,data["dev"],device,mode)
                label=f"{mode}-{seed}"
                record(label,other)
                for r,a,b in zip(rows,aligned,other):
                    r["policies"][label]["cells_changed_vs_aligned"]=int((a!=b).sum())
    summary=summarize(rows)
    payload=dict(extraction=extraction,params=dict(hidden=12,anchors=3,rank=4,steps=256,batch=8),
                 fits=[s for _,s in states],summary=summary,platform=platform.platform(),torch=str(torch.__version__),
                 device=str(device),threads=args.threads,seconds=time.perf_counter()-start,
                 source_sha=sha(Path(__file__)),model_sha=sha(HERE/"relations.py"),protocol_sha=sha(HERE/"RELATIONS-PROTOCOL.md"),
                 n=256)
    (args.out/"relation-rows.json.gz").write_bytes(gzip.compress(json.dumps(rows,separators=(",",":")).encode(),mtime=0))
    payload["ledger_sha"]=sha(args.out/"relation-rows.json.gz")
    (args.out/"relation-summary.json").write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
