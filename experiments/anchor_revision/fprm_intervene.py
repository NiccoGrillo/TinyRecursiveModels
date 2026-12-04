"""Retrospective matched FPRM interventions at native iteration 100."""
import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from fprm_sudoku import DATA, SOURCE, WEIGHTS, first, load_model, sha

HERE=Path(__file__).resolve().parent
ARM_NAMES=("weaken","strengthen","null")


def probs(z):
    x=z.double()
    s=torch.where(x>=0,1+x,1/(1-x+1e-30))
    return s/s.sum(-1,keepdim=True),x.softmax(-1)


def save_json(path,data):
    path.write_bytes(gzip.compress((json.dumps(data,separators=(",",":"))+"\n").encode(),mtime=0))


def get_pairs(rows):
    result={}
    for r in rows:
        anchors=[c for c in r["cells"] if c["stable20"] and c["stablemax100"]>=.90]
        good=[c for c in anchors if c["correct100"]]
        matches=[]
        for c in sorted((c for c in anchors if not c["correct100"]),key=lambda v:v["cell"]):
            partner=min(good,key=lambda k:(abs(k["stablemax100"]-c["stablemax100"]),k["cell"]))
            good.remove(partner)
            matches.append((c["cell"],partner["cell"]))
        if matches:result[r["id"]]=matches
    return result


def readout(model,carry):
    y=carry.inner_carry.z_L_state["y"]
    return model.inner.lm_head(y)[0,model.inner.puzzle_emb_len:]


def fingerprint(v):
    return hashlib.sha256(v.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def patch(model,carry,site,key):
    z=readout(model,carry)
    leader,runner=map(int,z[site].float().topk(2).indices)
    margin=float(z[site,leader]-z[site,runner])
    state=carry.inner_carry.z_L_state
    i=site+model.inner.puzzle_emb_len
    h=state["y"][0,i].double()
    # Native CastedLinear multiplies by this quantized weight.
    w=model.inner.lm_head.weight.to(state["y"].dtype).double()
    inverse=torch.linalg.pinv(w)
    seed=int(hashlib.sha256(key.encode()).hexdigest()[:12],16)
    v=torch.randn(len(h),dtype=torch.float64,generator=torch.Generator().manual_seed(seed))
    null=v-inverse@(w@v)
    null=null/null.norm()
    trials=[]
    for scale in (.5,.25,.125):
        delta=inverse[:,leader]*(margin*scale)
        arms={}
        meta={}
        for name,direction in zip(ARM_NAMES,(-delta,delta,null*delta.norm())):
            clone=copy.deepcopy(carry)
            clone.inner_carry.z_L_state["y"][0,i]=(h+direction).to(state["y"].dtype)
            new=readout(model,clone)
            shift=(new-z).double()[site]
            dose=margin*scale
            target=-dose if name=="weaken" else dose if name=="strengthen" else 0.
            error=shift.clone()
            error[leader]-=target
            non_top=error.clone()
            non_top[leader]=0.
            actual=(clone.inner_carry.z_L_state["y"][0,i].double()-h).norm().item()
            p,_=probs(new[site])
            ok=(bool(torch.isfinite(new).all()) and torch.equal(z.argmax(-1),new.argmax(-1)) and
                float(non_top.abs().max())<=max(.5,.05*dose) and
                abs(float(error[leader]))<=(.1*dose if name!="null" else max(.5,.05*dose)))
            meta[name]=dict(dose=actual,desired_margin_change=target,actual_top_shift=float(shift[leader]),
                         max_other_logit_change=float(non_top.abs().max()),realized_top_confidence=float(p[leader]),valid=ok)
            arms[name]=clone
        norm=[m["dose"] for m in meta.values()]
        valid=all(m["valid"] for m in meta.values()) and min(norm)>0 and max(norm)/min(norm)<=1.05
        trials.append(dict(scale=scale,valid=valid,arms=meta))
        if valid:return arms,trials
    return {},trials


@torch.inference_mode()
def collect_original(model,x,y,watch,uid):
    batch={"inputs":torch.tensor(x,dtype=torch.long)[None],"puzzle_identifiers":torch.zeros(1,dtype=torch.long)}
    c=model.initial_carry(batch)
    snapshot=None
    history=[]
    trajectory=[]
    with torch.autocast("cpu",dtype=torch.bfloat16,cache_enabled=True):
        for t in range(1,401):
            c,out=model(c,batch)
            z=out["logits"][0]
            history.append(z.argmax(-1).numpy().astype("uint8"))
            if watch:
                a,b=probs(z[44])
                trajectory.append([a.numpy(),b.numpy()])
            if t==100:
                assert torch.equal(readout(model,c),z)
                snapshot=(copy.deepcopy(c),torch.get_rng_state().clone())
            if bool(c.halted.item()):break
    return snapshot,np.stack(history),batch,np.array(trajectory)


@torch.inference_mode()
def follow(model,batch,c,rng):
    torch.set_rng_state(rng)
    p=[]
    start=time.perf_counter()
    with torch.autocast("cpu",dtype=torch.bfloat16,cache_enabled=True):
        for _ in range(101,401):
            c,out=model(c,batch)
            z=out["logits"][0]
            assert torch.isfinite(z).all()
            p.append(z.argmax(-1).numpy().astype("uint8"))
            if bool(c.halted.item()):break
    return np.stack(p),bool(c.halted.item()),time.perf_counter()-start


def metrics(p,base,seen100,x,y,site,native_stop):
    correct=p==y
    known=p[:,site]==y[site]
    wrong=p[:,site]!=seen100[site]
    durable=np.convolve(known.astype(int),np.ones(10,int),mode="valid")==10 if len(known)>=10 else []
    other=(x==1)
    other[site]=False
    blank_count=int(other.sum())
    measures={}
    curves=[]
    for t in range(101,401):
        j=min(t-101,len(p)-1)
        k=min(t-101,len(base)-1)
        good=correct[j]
        ref=base[k]==y
        gains=int((other&good&~ref).sum())
        losses=int((other&~good&ref).sum())
        errs=int((~good&other).sum())
        referrs=int((~ref&other).sum())
        curves.append([t,errs,referrs,gains,losses])
        if t in (101,125,200,400):
            measures[t]=dict(errs=errs,baseline_errs=referrs,gains=gains,losses=losses,
                             active=(t<=100+len(p)),baseline_active=(t<=100+len(base)),
                             exact=bool(good.all()),target_correct=bool(known[j]))
    return dict(stop=100+len(p),native_halted=native_stop,other_blanks=blank_count,
                first_target_change=first(wrong,101),first_target_correct=first(known,101),
                first_durable_target_correct=first(durable,101),first_board_exact=first(correct.all(1),101),
                terminal_exact=bool(correct[-1].all()),terminal_target_correct=bool(known[-1]),
                lost_once_exact=bool((correct[:-1].all(1)&~correct[1:].all(1)).any()),checkpoints=measures,other_blank_curves=curves)


def main():
    p=argparse.ArgumentParser()
    for k in ("source","weights","data","config","out","curves"):p.add_argument("--"+k,type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    model,_=load_model(args)
    inp=np.load(args.data,allow_pickle=False)
    previous=json.load(gzip.open(HERE/"fprm_sudoku_result.json.gz"))
    original=previous["rows"]
    assert previous["completed"]
    matches=get_pairs(original)
    assert len(matches)==2 and sum(map(len,matches.values()))==5
    captures={}
    ids=inp["cal_ids"].tolist()
    for r in original:
        uid=r["id"]
        idx=ids.index(uid)
        x,y=inp["cal_x"][idx],inp["cal_y"][idx]
        snap,hist,batch,curve=collect_original(model,x,y,uid.startswith("d06350578dae"),uid)
        assert len(hist)==r["iterations"] and first((hist==y).all(1),1)==r["first_exact"]
        if uid in matches:
            assert snap is not None and all(
                int((hist[99,c["cell"]]==y[c["cell"]]))==int(c["correct100"]) and
                first(hist[100:,c["cell"]]!=hist[99,c["cell"]],101)==c["first_later_change"]
                for c in r["cells"])
            captures[uid]=(snap,hist,batch,x,y,r["native_halted"])
        if len(curve):
            # Release anonymous candidate indices, ordered by concentration at t=100.
            token_order=2+np.argsort(-curve[99,0,2:],kind="stable")
            correct_index=int(np.flatnonzero(token_order==y[44])[0])
            save_json(args.curves,dict(id=uid,cell_zero_based=44,actual_iterations=list(range(1,len(curve)+1)),
                    vocabulary="Nine anonymized legal digits ranked by iteration-100 StableMax probability; both transforms normalized across all 11 tokens, omitted mass is two reserved symbols.",
                    original_wrong_candidate=0,correct_candidate=correct_index,
                    stablemax=curve[:,0][:,token_order].tolist(),softmax=curve[:,1][:,token_order].tolist()))
        if len(captures)==len(matches):break
    records=[]
    total=sum(2*len(pairs) for pairs in matches.values())
    for uid,pairs in matches.items():
        (start,rng),hist,batch,x,y,baseline_halt=captures[uid]
        base=hist[100:]
        # Exact native continuation recheck once per starting root, not once per scored cell.
        restored,halt,_=follow(model,batch,copy.deepcopy(start),rng)
        assert np.array_equal(restored,base) and halt==baseline_halt
        metadata={k:fingerprint(v) for k,v in start.inner_carry.z_L_state.items()}
        for wrong,control in pairs:
            for site,tag in ((wrong,"identified_wrong"),(control,"matched_correct")):
                with torch.inference_mode(),torch.autocast("cpu",dtype=torch.bfloat16,cache_enabled=True):
                    arms,trials=patch(model,start,site,f"fprm-null/{uid}/{site}")
                item=dict(id=uid,site=site,paired_site=control if site==wrong else wrong,category=tag,
                          start_state_hashes=metadata,numerical_trials=trials,valid=bool(arms),arms={})
                item["arms"]["identity"]=metrics(base,base,hist[99],x,y,site,baseline_halt)
                for name,child in arms.items():
                    trajectory,early,secs=follow(model,batch,child,rng)
                    out=metrics(trajectory,base,hist[99],x,y,site,early)
                    out["continuation_seconds"]=secs
                    item["arms"][name]=out
                records.append(item)
                payload=dict(source_sha=sha(__file__),protocol_sha=sha(HERE/"PROTOCOL-fprm-intervention.md"),
                     prior_sha=sha(HERE/"fprm_sudoku_result.json.gz"),model_source=SOURCE,weights_sha=WEIGHTS,
                     data_sha=DATA,completed=len(records)==total,records=records)
                save_json(args.out,payload)
                print(uid[:9],site,tag,"valid",bool(arms),"finished",len(records),"/",total,flush=True)


if __name__=="__main__":
    main()
