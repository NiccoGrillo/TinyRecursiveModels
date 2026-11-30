"""Condition a fresh native TRM transiently on selected predictions from two views.

The selector and inference function receive only visible givens. Reference solutions
enter the independent scoring function after all policies have committed their outputs.
All reported positions/counts are aggregated within parent; no grids are exported.
"""
import argparse
import json
from pathlib import Path
import time

import torch

from experiments.parallel_hypotheses_guided.extract import WEIGHT_SHA, batch_for, load_adapter, sha, shift_tokens, steps
from experiments.parallel_hypotheses_worlds.native import State


RECIPIENTS = ("joint", "only_A", "only_B", "placebo", "all_A", "all_B", "empty")


def unshift(tokens):
    return torch.where(tokens >= 2, (tokens - 3) % 9 + 2, tokens)


def proposals(a, b, blank):
    """Choose at most two different cells per source; all ties use original cell order."""
    pa, da = a.max(-1)
    pb, db = b.max(-1)
    distinct = blank & (da != db)
    masks = []
    for own, other, digit, assigned in ((pa,b,da,pa>=pb),(pb,a,db,pb>pa)):
        eligible = distinct & assigned
        rival = other.gather(-1,digit.unsqueeze(-1)).squeeze(-1)
        margin = (own-rival).masked_fill(~eligible,-torch.inf)
        best = margin.argsort(dim=1,descending=True,stable=True)[:,:2]
        mask = torch.zeros_like(blank).scatter_(1,best,True) & eligible
        masks.append(mask)
    return da+2, db+2, masks[0], masks[1]


def recipient_inputs(x, a, b, from_a, from_b):
    both = from_a | from_b
    return {
        "joint": torch.where(from_a,a,torch.where(from_b,b,x)),
        "only_A": torch.where(from_a,a,x),
        "only_B": torch.where(from_b,b,x),
        "placebo": torch.where(from_a,b,torch.where(from_b,a,x)),
        "all_A": torch.where(both,a,x),
        "all_B": torch.where(both,b,x),
        "empty": x,
    }


def elapsed(device, timings, name, work):
    if device.type=="cuda":
        torch.cuda.synchronize(device)
    start=time.perf_counter()
    value=work()
    if device.type=="cuda":
        torch.cuda.synchronize(device)
    timings[name]=timings.get(name,0.)+time.perf_counter()-start
    return value


@torch.inference_mode()
def infer(adapter, x, timings):
    device=x.device
    b=batch_for(torch.cat((x,shift_tokens(x))))
    warm,z=elapsed(device,timings,"pair8",lambda:steps(adapter,adapter.initial(b),b,8))
    za,zb=z.chunk(2)
    probs_a=za[...,2:11].float().softmax(-1)
    probs_b=zb[...,2:11].float().softmax(-1).roll(-1,dims=-1)
    da,db,from_a,from_b=proposals(probs_a,probs_b,x==1)
    boards=recipient_inputs(x,da,db,from_a,from_b)
    serial=State(warm.z_H[:len(x)],warm.z_L[:len(x)])
    original=batch_for(x)
    _,zs=elapsed(device,timings,"serial_extra20",lambda:steps(adapter,serial,original,20))
    # Branch raw readouts include all token classes. The confidence winner uses legal-digit probabilities.
    pred=dict(raw_A=za.argmax(-1),raw_B=unshift(zb.argmax(-1)),serial28=zs.argmax(-1),
              cellwise=torch.where(probs_a.amax(-1)>=probs_b.amax(-1),da,db),
              mean_probability=(probs_a+probs_b).argmax(-1)+2)
    first={}
    for name, written in boards.items():
        def read_message():
            presented=batch_for(written)
            carry,_=steps(adapter,adapter.initial(presented),presented,4)
            after_first,z1=steps(adapter,carry,original,1)
            _,final=steps(adapter,after_first,original,7)
            return z1.argmax(-1),final.argmax(-1)
        first[name],pred[name]=elapsed(device,timings,"recipient_"+name,read_message)
    return pred,first,(da,db,from_a,from_b)


def certified(pred, givens):
    grids=pred.reshape(-1,9,9)
    boxes=grids.reshape(-1,3,3,3,3).permute(0,1,3,2,4).reshape(-1,9,9)
    digits=torch.arange(2,11,device=pred.device)
    checks=[grid.sort(-1).values.eq(digits).all(-1).all(-1)
            for grid in (grids,grids.transpose(1,2),boxes)]
    return checks[0] & checks[1] & checks[2] & ((givens==1)|(pred==givens)).all(-1)


def score(x, target, pred, first, selection, ids):
    # CPU scoring happens only after the label-free computation has finished.
    x,y=x.cpu(),target.cpu()
    pred={k:v.cpu() for k,v in pred.items()}
    first={k:v.cpu() for k,v in first.items()}
    da,db,ma,mb=(t.cpu() for t in selection)
    legal={k:certified(v,x) for k,v in pred.items()}
    exact={k:(v==y).all(-1) for k,v in pred.items()}
    if any(not torch.equal(legal[k],exact[k]) for k in pred):
        raise ValueError("A purported unique-board certificate and reference disagree")
    rows=[]
    for i,key in enumerate(ids):
        blank=x[i]==1
        joint=pred["joint"][i]
        sel_a,sel_b=ma[i],mb[i]
        row={"id":key,"blanks":int(blank.sum()),"disputed_blanks":int(((da[i]!=db[i])&blank).sum()),
             "selected":{},"exact":{k:bool(v[i]) for k,v in exact.items()},
             "certified":{k:bool(v[i]) for k,v in legal.items()},
             "raw_both_wrong":not bool(exact["raw_A"][i] or exact["raw_B"][i]),
             "cell_errors":{k:int((v[i]!=y[i]).sum()) for k,v in pred.items()},
             "first_restored":{},"joint_changes":{}}
        for name,sm,own,rival in (("A",sel_a,da[i],db[i]),("B",sel_b,db[i],da[i])):
            row["selected"][name]=dict(n=int(sm.sum()),own_correct=int(((own==y[i])&sm).sum()),
                                        rival_correct=int(((rival==y[i])&sm).sum()))
        for name in RECIPIENTS:
            row["first_restored"][name]=dict(changes_vs_empty=int((first[name][i]!=first["empty"][i]).sum()),
                                              correct=int((first[name][i]==y[i]).sum()))
            v=pred[name][i]
            row["joint_changes"][name]=dict(gains=int(((joint==y[i])&(v!=y[i])).sum()),
                                             losses=int(((joint!=y[i])&(v==y[i])).sum()))
        for group,mask in (("A_only",(da[i]==y[i])&(db[i]!=y[i])),
                           ("B_only",(db[i]==y[i])&(da[i]!=y[i])),
                           ("both",(da[i]==y[i])&(db[i]==y[i])),
                           ("neither",(da[i]!=y[i])&(db[i]!=y[i]))):
            mask=mask&blank
            empty=pred["empty"][i]
            row["joint_changes"]["source_"+group]=dict(n=int(mask.sum()),
                gains=int((mask&(joint==y[i])&(empty!=y[i])).sum()),
                losses=int((mask&(joint!=y[i])&(empty==y[i])).sum()))
        # A deployable certificate needs no labels. All two-view recipient policies have paid
        # for both raw predictions. A pure serial-28 policy must use its own certificate alone.
        for name in RECIPIENTS:
            source=next((p for p in ("raw_A","raw_B",name) if bool(legal[p][i])),None)
            row.setdefault("certificate_first",{})[name]=source
        rows.append(row)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("data","config","weights","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    args=p.parse_args()
    manifest=json.loads(Path(__file__).with_name("manifest.json").read_text())
    assert sha(args.weights)==WEIGHT_SHA and sha(args.data)==manifest["data_sha"]
    records=json.loads(args.data.read_text())
    ids=[r["id"] for r in records]
    assert ids==manifest["ids"] and len(set(ids))==512
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=torch.device("cuda")
    adapter=load_adapter(args.weights,args.config,device)
    rows=[]
    timings={}
    start=time.perf_counter()
    for offset in range(0,len(records),8):
        chunk=records[offset:offset+8]
        x=torch.tensor([r["board"] for r in chunk],device=device)+1
        pred,first,selection=infer(adapter,x,timings)
        y=torch.tensor([r["solution"] for r in chunk])+1
        rows.extend(score(x,y,pred,first,selection,ids[offset:offset+len(chunk)]))
        if len(rows)%64==0:
            print("scored",len(rows),flush=True)
    payload=dict(rows=rows,timings=timings,wall_seconds=time.perf_counter()-start,weights_sha=sha(args.weights),
                 config_sha=sha(args.config),data_sha=sha(args.data),source_sha=sha(Path(__file__)),
                 torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),peak_bytes=torch.cuda.max_memory_allocated(),
                 batch_parents=8,macros=dict(raw_A=8,raw_B=8,cellwise=16,mean_probability=16,serial28=28,
                                           **{k:28 for k in RECIPIENTS}),
                 note="empty standalone=12; empty passed both views for controlled accounting. Serial timing extra20 reuses identity-8. First restored is macro five of the recipient.")
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"handoff.json").write_text(json.dumps(payload,separators=(",",":"))+"\n")
    print({k:sum(r["exact"][k] for r in rows) for k in rows[0]["exact"]},flush=True)


if __name__=="__main__":
    main()
