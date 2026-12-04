"""Bounded observational replay of the released FPRM Sudoku checkpoint."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch
import yaml


DEPTHS = (1, 10, 25, 50, 100, 200, 400)
WEIGHTS = "6daec5f499d115beb14e23f3a9cf56d1166b99c1ccd36b185a19ea5dfec9a137"
CONFIG = "93b986e2979be1cb2daf2eda95738ec704681cf06c2146e35274a50e96c6d0a2"
SOURCE = "b291252387b2656d7a7bc2719d9317e6d812b283"
DATA = "aa7538c424e234e4cc6385c07b42db3e3bf432c84d4281926133839e34aa2bfd"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_model(args):
    if sha(args.weights)!=WEIGHTS or sha(args.config)!=CONFIG or sha(args.data)!=DATA:
        raise ValueError("input digest mismatch")
    if subprocess.check_output(["git","rev-parse","HEAD"],cwd=args.source,text=True).strip()!=SOURCE:
        raise ValueError("release checkout mismatch")
    sys.path.insert(0,str(args.source.resolve()))
    from models.fixed_point_reasoning.fprm import FixedPointReasoningModel_ACTV1
    cfg=yaml.safe_load(args.config.read_text())["arch"]
    cfg={k:v for k,v in cfg.items() if k not in ("name","loss")}
    cfg.update(batch_size=1,seq_len=81,vocab_size=11,num_puzzle_identifiers=1,
               max_iter_eval=35000,stepsize_decay_eval=.997,decay_patience=10)
    model=FixedPointReasoningModel_ACTV1(cfg).eval()
    state=torch.load(args.weights,map_location="cpu",weights_only=True)
    for prefix in ("_orig_mod.","model."):
        if all(k.startswith(prefix) for k in state):
            state={k[len(prefix):]:v for k,v in state.items()}
    model.load_state_dict(state,strict=True)
    model.set_num_iters()
    return model,cfg


@torch.inference_mode()
def run_one(model,x):
    batch={"inputs":torch.tensor(x,dtype=torch.long)[None],"puzzle_identifiers":torch.zeros(1,dtype=torch.long)}
    indices,stable,ordinary,resid,stepsize=[],[],[],[],[]
    begin=time.perf_counter()
    with torch.autocast("cpu",dtype=torch.bfloat16,cache_enabled=True):
        carry=model.initial_carry(batch)
        for _ in range(400):
            carry,out=model(carry,batch)
            logits=out["logits"][0].double()
            s=torch.where(logits>=0,1+logits,1/(1-logits+1e-30))
            p=s/s.sum(-1,keepdim=True)
            assert torch.isfinite(p).all()
            indices.append(logits.argmax(-1).numpy().astype("uint8"))
            stable.append(p.max(-1).values.numpy().astype("float32"))
            ordinary.append(logits.softmax(-1).max(-1).values.numpy().astype("float32"))
            state=carry.inner_carry.z_L_state
            resid.append(float(state["residues"].max()))
            stepsize.append(float(state["stepsize"].max()))
            if bool(carry.halted.item()):
                break
    return np.array(indices),np.array(stable),np.array(ordinary),resid,stepsize,bool(carry.halted.item()),time.perf_counter()-begin


def first(mask, offset):
    hits=np.flatnonzero(mask)
    return int(hits[0])+offset if len(hits) else None


def analyze(uid,x,y,pred,confidence,soft,resid,stepsize,halt,seconds):
    n=len(pred)
    blank=x==1
    good=pred==y
    assert blank.any()
    snaps={}
    for d in DEPTHS:
        i=min(d,n)-1
        snaps[d]=dict(exact=bool(good[i].all()),blank_correct=int(good[i,blank].sum()),
                      stablemax_quantiles=np.quantile(confidence[i,blank],[0,.25,.5,.75,1]).tolist(),
                      softmax_quantiles=np.quantile(soft[i,blank],[0,.25,.5,.75,1]).tolist(),
                      observed_iter=i+1,residual=resid[i],stepsize=stepsize[i])
    cells=[]
    if n>=100:
        for j in np.flatnonzero(blank):
            steady=bool((pred[80:100,j]==pred[99,j]).all())
            tail=good[100:,j]
            durable=np.convolve(tail.astype("int16"),np.ones(10,dtype="int16"),mode="valid")==10 if len(tail)>=10 else []
            # Specify persistence ending at iteration 100 and beginning at iteration 101 separately.
            earlier=np.flatnonzero(pred[:99,j]!=pred[99,j])
            run_length=99-int(earlier[-1]) if len(earlier) else 100
            cells.append(dict(cell=int(j),correct100=bool(good[99,j]),stable20=steady,
                uninterrupted_prefix=run_length,stablemax100=float(confidence[99,j]),softmax100=float(soft[99,j]),
                first_later_change=first(pred[100:,j]!=pred[99,j],101),
                first_later_correct=first(tail,101),first_later_durable_correct=first(durable,101),
                correct_end=bool(good[-1,j]),last20_correct=bool(good[-20:,j].all()),
                last20_low_change=bool((pred[-20:,j]==pred[-1,j]).all())))
    return dict(id=uid,iterations=n,native_halted=halt,cap_censored=not halt,seconds=seconds,blanks=int(blank.sum()),
        first_exact=first(good.all(1),1),ever_lost_exact=bool((good[:-1].all(1)&~good[1:].all(1)).any()),
        blank_switches=int((pred[:-1,blank]!=pred[1:,blank]).sum()),
        wrong_to_correct=int((~good[:-1,blank]&good[1:,blank]).sum()),
        correct_to_wrong=int((good[:-1,blank]&~good[1:,blank]).sum()),snapshots=snaps,cells=cells)


def summarize(rows):
    by={}
    for r in rows:
        for c in r["cells"]:
            key=("right" if c["correct100"] else "wrong")+("-stable-high" if c["stable20"] and c["stablemax100"]>=.90 else "-stable-low" if c["stable20"] else "-unstable")
            by.setdefault(key,[]).append((r,c))
    stats={}
    for key,records in by.items():
        stats[key]=dict(cells=len(records),parents=len({r["id"] for r,c in records}),
             eligible_10_later=sum(r["iterations"]>=110 for r,c in records),
             changed=sum(c["first_later_change"] is not None for r,c in records),
             later_correct=sum(c["first_later_correct"] is not None for r,c in records),
             durable_correct=sum(c["first_later_durable_correct"] is not None for r,c in records),
             end_correct=sum(c["correct_end"] for r,c in records))
    snapshots={d:dict(exact=sum(r["snapshots"][d]["exact"] for r in rows),
                      observed=sum(r["iterations"]>=d for r in rows),
                      blank_correct=sum(r["snapshots"][d]["blank_correct"] for r in rows)) for d in DEPTHS}
    return dict(groups=stats,snapshots=snapshots,blanks=sum(r["blanks"] for r in rows),
                native_halted=sum(r["native_halted"] for r in rows),
                cap_censored=sum(r["cap_censored"] for r in rows),
                blank_switches=sum(r["blank_switches"] for r in rows),
                wrong_to_correct=sum(r["wrong_to_correct"] for r in rows),
                correct_to_wrong=sum(r["correct_to_wrong"] for r in rows))


def main():
    p=argparse.ArgumentParser()
    for name in ("data","source","config","weights","out"):p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    model,cfg=load_model(args)
    data=np.load(args.data,allow_pickle=False)
    ids=data["cal_ids"].tolist()
    order=sorted(range(len(ids)),key=lambda i:hashlib.sha256(("anchor-fprm-v1/"+ids[i]).encode()).hexdigest())[:24]
    xs,ys=data["cal_x"],data["cal_y"]
    rows=[]
    for k,i in enumerate(order):
        x,y=xs[i],ys[i]
        row=analyze(ids[i],x,y,*run_one(model,x))
        rows.append(row)
        print(k+1,row["iterations"],round(row["seconds"],2),flush=True)
        tmp=args.out.with_suffix(".tmp")
        report=dict(protocol_sha=sha(Path(__file__).with_name("PROTOCOL-fprm.md")),source_sha=sha(__file__),
                    checkpoint_sha=WEIGHTS,config_sha=CONFIG,source_commit=SOURCE,data_sha=DATA,
                    trace_seed=17,threads=torch.get_num_threads(),torch=str(torch.__version__),platform=platform.platform(),
                    config=cfg,completed=len(rows)==24,rows=rows,summary=summarize(rows))
        tmp.write_bytes(gzip.compress((json.dumps(report,separators=(",",":"))+"\n").encode(),mtime=0))
        os.replace(tmp,args.out)


if __name__=="__main__":
    main()
