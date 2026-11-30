"""Replicate other-source versus same-source provisional writes across two orientations."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.parallel_hypotheses_guided.channel_audit import receive
from experiments.parallel_hypotheses_guided.handoff import (
    State, WEIGHT_SHA, batch_for, certified, elapsed, load_adapter, proposals,
    recipient_inputs, sha, shift_tokens, steps, unshift,
)


HERE=Path(__file__).resolve().parent
ORIENTATIONS=("A","B")
ARMS=("empty","only_A","only_B","joint")


def encode(x,orientation):
    return x if orientation=="A" else shift_tokens(x)


def decode(x,orientation):
    return x if orientation=="A" else unshift(x)


@torch.inference_mode()
def infer(adapter,x,timings):
    """Select from legal visible inputs; never accept solutions or parent IDs here."""
    pair=batch_for(torch.cat((x,shift_tokens(x))))
    warm,z=elapsed(x.device,timings,"sources_pair8",lambda:steps(adapter,adapter.initial(pair),pair,8))
    za,zb=z.chunk(2)
    def select():
        a=za[...,2:11].float().softmax(-1)
        b=zb[...,2:11].float().softmax(-1).roll(-1,dims=-1)
        da,db,ma,mb=proposals(a,b,x==1)
        inputs=recipient_inputs(x,da,db,ma,mb)
        return a,b,da,db,ma,mb,inputs
    a,b,da,db,ma,mb,inputs=elapsed(x.device,timings,"selection",select)
    predictions={"raw_A":za.argmax(-1),"raw_B":unshift(zb.argmax(-1))}
    n=len(x)
    for rotation in ORIENTATIONS:
        part=slice(0,n) if rotation=="A" else slice(n,2*n)
        original=encode(x,rotation)
        b0=batch_for(original)
        s=State(warm.z_H[part],warm.z_L[part])
        _,serial=elapsed(x.device,timings,"serial_extra20_"+rotation,lambda:steps(adapter,s,b0,20))
        predictions[rotation+"_serial28"]=decode(serial.argmax(-1),rotation)
        for name in ARMS:
            written=encode(inputs[name],rotation)
            assert torch.equal(decode(written,rotation),inputs[name])
            assert torch.equal(written!=original,inputs[name]!=x)
            result=elapsed(x.device,timings,rotation+"_"+name,lambda:receive(adapter,written,original))
            predictions[rotation+"_"+name]=decode(result,rotation)
        empty=predictions[rotation+"_empty"]
        for name in ARMS:
            no_write=(inputs[name]==x).all(-1)
            assert torch.equal(predictions[rotation+"_"+name][no_write],empty[no_write])
    return predictions,(a,b,da,db,ma,mb)


def score(x,y,ids,predictions,selection):
    x,y=x.cpu(),y.cpu()
    a,b,da,db,ma,mb=(t.cpu() for t in selection)
    pa,pb=a.amax(-1),b.amax(-1)
    dispute=(da!=db)&(x==1)
    ca=pa-b.gather(-1,(da-2).unsqueeze(-1)).squeeze(-1)
    cb=pb-a.gather(-1,(db-2).unsqueeze(-1)).squeeze(-1)
    exact={}
    certificates={}
    for k,pred in predictions.items():
        pred=pred.cpu()
        exact[k]=(pred==y).all(-1)
        certificates[k]=certified(pred,x)
        assert torch.equal(exact[k],certificates[k])
    rows=[]
    for i,key in enumerate(ids):
        d=dispute[i]
        row=dict(id=key,disputed=int(d.sum()),confidence_ties=int(((pa[i]==pb[i])&d).sum()),
                 sides={},exact={k:bool(v[i]) for k,v in exact.items()},raw_first={})
        row["raw_both_wrong"]=not(row["exact"]["raw_A"] or row["exact"]["raw_B"])
        for side,assigned,mask,own,w,margin in (
                ("A",d&(pa[i]>=pb[i]),ma[i],da[i],pa[i],ca[i]),
                ("B",d&(pb[i]>pa[i]),mb[i],db[i],pb[i],cb[i])):
            assert not (mask & ~assigned).any()
            row["sides"][side]=dict(owned=int(assigned.sum()),written=int(mask.sum()),
                selected_confidence_ties=int(((pa[i]==pb[i])&mask).sum()),
                correct=int(((own==y[i])&mask).sum()),confidence_sum=float(w[mask].sum()),
                margin_sum=float(margin[mask].sum()))
        for rotation in ORIENTATIONS:
            for name in ARMS:
                policy=rotation+"_"+name
                row["raw_first"][policy]=next((k for k in ("raw_A","raw_B",policy) if bool(certificates[k][i])),None)
            serial=rotation+"_serial28"
            row["raw_first"][serial]=next((k for k in ("raw_"+rotation,serial) if bool(certificates[k][i])),None)
        rows.append(row)
    return rows


def pairs(rows,k,j):
    gains=sum(r["exact"][k] and not r["exact"][j] for r in rows)
    losses=sum(r["exact"][j] and not r["exact"][k] for r in rows)
    return dict(n=len(rows),gains=gains,losses=losses,delta=(gains-losses)/len(rows) if rows else None)


def report(rows):
    wrong=[r for r in rows if r["raw_both_wrong"]]
    d=np.array([[int(r["exact"]["A_only_B"])-int(r["exact"]["A_only_A"]),
                 int(r["exact"]["B_only_A"])-int(r["exact"]["B_only_B"])] for r in rows])
    per_parent=d.mean(1)
    bs=np.random.default_rng(9101).choice(per_parent,(5000,len(rows)),replace=True).mean(1)
    interval=np.quantile(bs,[.025,.975]).tolist()
    policy={}
    for rotation,other in (("A","B"),("B","A")):
        own=rotation+"_only_"+rotation
        opposite=rotation+"_only_"+other
        out={}
        for k in (own,opposite):
            out[k]={ref:dict(all=pairs(rows,k,ref),both_raw_wrong=pairs(wrong,k,ref))
                    for ref in (own,opposite,rotation+"_joint",rotation+"_empty",rotation+"_serial28") if ref!=k}
        policy[rotation]=out
    sides={}
    for side in ORIENTATIONS:
        st=[r["sides"][side] for r in rows]
        n=sum(s["written"] for s in st)
        sides[side]=dict(owned=sum(s["owned"] for s in st),written=n,correct=sum(s["correct"] for s in st),
                         selected_confidence_ties=sum(s["selected_confidence_ties"] for s in st),
                         mean_selected_confidence=sum(s["confidence_sum"] for s in st)/n if n else None,
                         mean_selected_margin=sum(s["margin_sum"] for s in st)/n if n else None)
    exact={k:sum(r["exact"][k] for r in rows) for k in rows[0]["exact"]}
    raw_first={k:sum(r["raw_first"][k] is not None for r in rows) for k in rows[0]["raw_first"]}
    ownership={k:0 for k in ("A_only","B_only","both","neither")}
    for row in rows:
        a,b=(row["sides"][k]["written"]>0 for k in ORIENTATIONS)
        key="both" if a and b else "A_only" if a else "B_only" if b else "neither"
        ownership[key]+=1
    return dict(n=len(rows),both_raw_wrong=len(wrong),exact=exact,raw_first=raw_first,
                paired_policies=policy,sides=sides,ownership=ownership,ties=sum(r["confidence_ties"] for r in rows),
                orientation_deltas=d.mean(0).tolist(),primary_delta=float(per_parent.mean()),paired_95=interval,
                registered_gate=bool(per_parent.mean()>=.05 and interval[0]>0 and (d.mean(0)>0).all()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","weights","config","out"):
        p.add_argument("--"+k,type=Path,required=True)
    args=p.parse_args()
    mp=HERE/"orientation-manifest.json"
    manifest=json.loads(mp.read_text())
    assert sha(args.data)==manifest["data_sha"] and sha(args.weights)==WEIGHT_SHA
    records=json.loads(args.data.read_text())
    ids=[r["id"] for r in records]
    assert ids==manifest["ids"] and len(set(ids))==384
    for old in ("manifest.json","training-manifest.json"):
        assert set(ids).isdisjoint(json.loads((HERE/old).read_text())["ids"])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=torch.device("cuda")
    adapter=load_adapter(args.weights,args.config,device)
    timings={}
    rows=[]
    start=time.perf_counter()
    for i in range(0,len(records),8):
        block=records[i:i+8]
        x=torch.tensor([r["board"] for r in block],device=device)+1
        preds,selection=infer(adapter,x,timings)
        y=torch.tensor([r["solution"] for r in block])+1
        rows.extend(score(x,y,ids[i:i+8],preds,selection))
        if len(rows)%64==0:
            print("scored",len(rows),flush=True)
    summary=report(rows)
    output=dict(rows=rows,summary=summary,wall_seconds=time.perf_counter()-start,timings=timings,
                source_sha=sha(Path(__file__)),protocol_sha=sha(HERE/"orientation.md"),
                handoff_sha=sha(HERE/"handoff.py"),recipient_sha=sha(HERE/"channel_audit.py"),
                data_sha=sha(args.data),manifest_sha=sha(mp),config_sha=sha(args.config),weights_sha=sha(args.weights),
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),peak_bytes=torch.cuda.max_memory_allocated(),
                batch_parents=8,macros=dict(raw_pair=16,serial28=28,recipient_policy=28,standalone_empty=12))
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"orientation.json").write_text(json.dumps(output,separators=(",",":"))+"\n")
    print("exact",summary["exact"],"effect",summary["primary_delta"],"interval",summary["paired_95"],flush=True)


if __name__=="__main__":
    main()
