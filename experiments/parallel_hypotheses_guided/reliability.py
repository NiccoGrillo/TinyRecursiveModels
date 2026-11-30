"""Conditional reliability study with disjoint fit/calibration parents and fixed evaluation."""
import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.decision_stability.clock import paired_binary_interval
from experiments.parallel_hypotheses_guided.channel_audit import givens_screen, receive
from experiments.parallel_hypotheses_guided.handoff import (
    State, WEIGHT_SHA, batch_for, certified, elapsed, load_adapter, proposals,
    sha, shift_tokens, steps, unshift,
)

HERE=Path(__file__).resolve().parent
THRESHOLDS=(.5,.6,.7,.8,.9)
FEATURES=("own_top","rival_at_own","rival_top","own_margin","rival_margin",
          "own_entropy","rival_entropy","js","givens_conflict")
HEADS=("learned","confidence")
RECIPIENTS=("learned","learned_A","learned_B","confidence","sparse","givens_screen","empty")


def features_and_writes(x,a,b):
    da,db,ma,mb=proposals(a,b,x==1)
    own=torch.where(ma[...,None],a,b)
    rival=torch.where(ma[...,None],b,a)
    va,ia=own.topk(2,-1)
    vb=rival.topk(2,-1).values
    # proposals() defines the digit even when topk's tie handling differs.
    digit=torch.where(ma,da,db)
    rival_at=rival.gather(-1,(digit-2).unsqueeze(-1)).squeeze(-1)
    def entropy(v):
        return -(v*v.clamp_min(1e-12).log()).sum(-1)
    ha,hb=entropy(own),entropy(rival)
    js=entropy(.5*(own+rival))-.5*(ha+hb)
    conflict=~givens_screen(x,digit)
    feat=torch.stack((va[...,0],rival_at,vb[...,0],va[...,0]-va[...,1],
                      vb[...,0]-vb[...,1],ha,hb,js,conflict.float()),-1)
    return dict(feat=feat,digit=digit,ma=ma,mb=mb)


@torch.inference_mode()
def extract(adapter,visible,device,timings,serial=False):
    """This function cannot read source solutions, IDs, or train/evaluation membership."""
    bank={}
    for x in visible.split(8):
        x=x.to(device)
        pair=batch_for(torch.cat((x,shift_tokens(x))))
        warm,z=elapsed(device,timings,"sources",lambda:steps(adapter,adapter.initial(pair),pair,8))
        def prepare():
            za,zb=z.chunk(2)
            a=za[...,2:11].float().softmax(-1)
            b=zb[...,2:11].float().softmax(-1).roll(-1,dims=-1)
            data=features_and_writes(x,a,b)
            data.update(raw_A=za.argmax(-1),raw_B=unshift(zb.argmax(-1)))
            return data
        data=elapsed(device,timings,"site_features",prepare)
        if serial:
            s=State(warm.z_H[:len(x)],warm.z_L[:len(x)])
            _,zs=elapsed(device,timings,"serial_extra20",lambda:steps(adapter,s,batch_for(x),20))
            data["serial28"]=zs.argmax(-1)
        for k,v in data.items():
            bank.setdefault(k,[]).append(v.cpu())
    return {k:torch.cat(v) for k,v in bank.items()}


def sites(bank, truth, sl):
    selected=(bank["ma"][sl]|bank["mb"][sl])
    return bank["feat"][sl][selected].double(), (bank["digit"][sl][selected]==truth[sl][selected]).double()


def fit(x,y):
    if len(x)==0 or not 0 < y.sum() < len(y):
        raise ValueError("Correct and incorrect provisional digits are required to fit the gate")
    mean=x.mean(0)
    scale=x.std(0,unbiased=False).clamp_min(1e-6)
    z=(x-mean)/scale
    w=torch.zeros(x.shape[1]+1,dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([w],max_iter=100,line_search_fn="strong_wolfe")
    def objective():
        opt.zero_grad()
        loss=F.binary_cross_entropy_with_logits(z@w[:-1]+w[-1],y)+.005*w[:-1].square().sum()
        loss.backward()
        return loss
    opt.step(objective)
    final=float(objective().detach())
    if not torch.isfinite(w).all() or not torch.isfinite(w.grad).all():
        raise ValueError("Nonfinite reliability fit")
    return dict(mean=mean.tolist(),scale=scale.tolist(),coefficients=w[:-1].detach().tolist(),
                intercept=float(w[-1].detach()),objective=final,gradient_max=float(w.grad.abs().max()),
                iterations=opt.state[w]["n_iter"])


def probability(head,x):
    mean=x.new_tensor(head["mean"],dtype=torch.float64)
    scale=x.new_tensor(head["scale"],dtype=torch.float64)
    weights=x.new_tensor(head["coefficients"],dtype=torch.float64)
    return ((x.double()-mean)/scale@weights+head["intercept"]).sigmoid()


def classification(head,x,y):
    p=probability(head,x)
    return dict(n=len(y),positive=int(y.sum()),prevalence=float(y.mean()),
                nll=float(F.binary_cross_entropy(p,y)),brier=float((p-y).square().mean()),
                accuracy_at_half=float(((p>=.5)==y.bool()).double().mean()))


def infer_messages(inputs,bank,heads,thresholds):
    """Produce all seven boards from proposals and frozen classifier state only."""
    selected=bank["ma"]|bank["mb"]
    digit=bank["digit"]
    learned=selected & (probability(heads["learned"],bank["feat"])>=thresholds["learned"])
    confidence=selected & (probability(heads["confidence"],bank["feat"][...,:1])>=thresholds["confidence"])
    masks=dict(learned=learned,learned_A=learned&bank["ma"],learned_B=learned&bank["mb"],
               confidence=confidence,sparse=selected,givens_screen=selected & ~bank["feat"][...,-1].bool(),
               empty=torch.zeros_like(selected))
    return {k:torch.where(mask,digit,inputs) for k,mask in masks.items()}


@torch.inference_mode()
def apply(adapter,written,original,device,timings,name):
    predictions=[]
    for msg,x in zip(written.split(8),original.split(8)):
        msg,x=msg.to(device),x.to(device)
        z=elapsed(device,timings,name,lambda:receive(adapter,msg,x))
        predictions.append(z.cpu())
    return torch.cat(predictions)


def calibrate(adapter,heads,bank,x,y,device,timings):
    curves={}
    thresholds={}
    for name in HEADS:
        sites_features=bank["feat"] if name=="learned" else bank["feat"][...,:1]
        probs=probability(heads[name],sites_features)
        curve=[]
        for threshold in THRESHOLDS:
            sm=(bank["ma"]|bank["mb"]) & (probs>=threshold)
            msg=torch.where(sm,bank["digit"],x)
            pred=apply(adapter,msg,x,device,timings,name)
            correct=(pred==y).all(-1)
            assert torch.equal(certified(pred,x),correct)
            curve.append(dict(threshold=threshold,exact=int(correct.sum()),n=len(x),
                              written=int(sm.sum()),written_correct=int((sm & (bank["digit"]==y)).sum()),
                              active=int(sm.any(1).sum())))
        best=max(curve,key=lambda row:(row["exact"],row["threshold"]))
        curves[name]=curve
        thresholds[name]=best["threshold"]
    return thresholds,curves


def evaluate(adapter,bank,x,y,ids,heads,thresholds,device,timings):
    messages=infer_messages(x,bank,heads,thresholds)
    pred={k:bank[k] for k in ("raw_A","raw_B","serial28")}
    for name,msg in messages.items():
        pred[name]=apply(adapter,msg,x,device,timings,name)
    # Targets are used only for offline scoring after inference for every deployed arm.
    legal={k:certified(v,x) for k,v in pred.items()}
    exact={k:v.eq(y).all(1) for k,v in pred.items()}
    assert all(torch.equal(legal[k],exact[k]) for k in pred)
    rows=[]
    for i,key in enumerate(ids):
        row=dict(id=key,exact={k:bool(v[i]) for k,v in exact.items()},writes={},raw_first={})
        for name,msg in messages.items():
            wm=msg[i]!=x[i]
            da=wm & bank["ma"][i]
            db=wm & bank["mb"][i]
            row["writes"][name]=dict(n=int(wm.sum()),correct=int((wm & (msg[i]==y[i])).sum()),
                                      A=int(da.sum()),B=int(db.sum()),
                                      correct_A=int((da & (msg[i]==y[i])).sum()),
                                      correct_B=int((db & (msg[i]==y[i])).sum()))
            row["raw_first"][name]=next((k for k in ("raw_A","raw_B",name) if bool(legal[k][i])),None)
        rows.append(row)
    return rows


def summarize(rows):
    exact=lambda name:[r["exact"][name] for r in rows]
    count={k:sum(exact(k)) for k in rows[0]["exact"]}
    paired={k:paired_binary_interval(exact("learned"),exact(k)) for k in count if k!="learned"}
    strict=[r for r in rows if r["exact"]["learned"] and
            not any(r["exact"][k] for k in ("raw_A","raw_B","learned_A","learned_B"))]
    writes={}
    for k in RECIPIENTS:
        stats=[r["writes"][k] for r in rows]
        n=sum(v["n"] for v in stats)
        good=sum(v["correct"] for v in stats)
        writes[k]=dict(written=n,correct=good,incorrect=n-good,
                       both_sides_active=sum(v["A"]>0 and v["B"]>0 for v in stats))
    gate=len(strict)>=10 and all(paired[k]["lower"]>0 for k in ("sparse","empty","confidence"))
    return dict(count=count,writes=writes,paired=paired,n=len(rows),strict=len(strict),
                strict_ids=[r["id"] for r in strict],
                strict_missed_empty=sum(not r["exact"]["empty"] for r in strict),
                strict_missed_serial=sum(not r["exact"]["serial28"] for r in strict),
                strict_missed_both=sum(not(r["exact"]["empty"] or r["exact"]["serial28"]) for r in strict),
                raw_first={k:sum(r["raw_first"][k] is not None for r in rows) for k in RECIPIENTS},
                registered_gate=gate,registered_performance=gate and paired["serial28"]["lower"]>0)


def read(path,manifest,n):
    metadata=json.loads(manifest.read_text())
    assert sha(path)==metadata["data_sha"]
    records=json.loads(path.read_text())
    ids=[r["id"] for r in records]
    assert ids==metadata["ids"] and len(set(ids))==n
    x=torch.tensor([r["board"] for r in records])+1
    y=torch.tensor([r["solution"] for r in records])+1
    return ids,x,y


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("train","data","weights","config","out"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    assert sha(args.weights)==WEIGHT_SHA
    ti,xt,yt=read(args.train,HERE/"training-manifest.json",768)
    ids,x,y=read(args.data,HERE/"manifest.json",512)
    assert not set(ti)&set(ids)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=torch.device("cuda")
    adapter=load_adapter(args.weights,args.config,device)
    start=time.perf_counter()
    timings=dict(train_extract={},calibrate={},eval_extract={},evaluate={})
    train=extract(adapter,xt,device,timings["train_extract"])
    xf,yf=sites(train,yt,slice(0,640))
    xc,yc=sites(train,yt,slice(640,None))
    heads,stats={},{}
    stage=time.perf_counter()
    for name in HEADS:
        feat=xf if name=="learned" else xf[:,:1]
        cal=xc if name=="learned" else xc[:,:1]
        head=fit(feat,yf)
        heads[name]=head
        stats[name]=dict(fit=classification(head,feat,yf),calibration=classification(head,cal,yc))
    timings["cpu_fit_seconds"]=time.perf_counter()-stage
    thresholds,curves=calibrate(adapter,heads,{k:v[640:] for k,v in train.items()},
                                xt[640:],yt[640:],device,timings["calibrate"])
    args.out.mkdir(exist_ok=True,parents=True)
    fit_path=args.out/"reliability-fit.json"
    fit_path.write_text(json.dumps(dict(features=FEATURES,heads=heads,thresholds=thresholds,
        calibration=curves,classifier=stats,fit_ids=ti[:640],calibration_ids=ti[640:],
        train_sha=sha(args.train),source_sha=sha(Path(__file__)),weights_sha=sha(args.weights)),indent=2)+"\n")
    print("Calibration complete, frozen thresholds",thresholds,flush=True)
    bank=extract(adapter,x,device,timings["eval_extract"],serial=True)
    rows=evaluate(adapter,bank,x,y,ids,heads,thresholds,device,timings["evaluate"])
    summary=summarize(rows)
    payload=dict(rows=rows,summary=summary,thresholds=thresholds,calibration=curves,classifier=stats,
                 fit_sha=sha(fit_path),source_sha=sha(Path(__file__)),protocol_sha=sha(HERE/"reliability.md"),
                 data_sha=sha(args.data),train_sha=sha(args.train),config_sha=sha(args.config),weights_sha=sha(args.weights),
                 manifest_sha=sha(HERE/"manifest.json"),training_manifest_sha=sha(HERE/"training-manifest.json"),
                 handoff_sha=sha(HERE/"handoff.py"),audit_sha=sha(HERE/"channel_audit.py"),
                 timings=timings,wall_seconds=time.perf_counter()-start,batch_parents=8,
                 torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),peak_bytes=torch.cuda.max_memory_allocated())
    (args.out/"reliability.json").write_text(json.dumps(payload,separators=(",",":"))+"\n")
    print(summary["count"],"strict",summary["strict"],"gate",summary["registered_gate"],flush=True)


if __name__=="__main__":
    main()
