"""Frozen-mask neural Sudoku audit. Oracle interventions use protected labels."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from experiments.parallel_hypotheses_guided.extract import (
    WEIGHT_SHA, batch_for, load_adapter, sha, shift_tokens, steps,
)
from experiments.parallel_hypotheses_guided.handoff import certified, elapsed, proposals


BASE = ("empty", "sparse_joint", "givens_screen")
ORACLES = ("oracle_clean_joint", "oracle_clean_A", "oracle_clean_B", "oracle_fill")
HERE = Path(__file__).resolve().parent


@torch.inference_mode()
def freeze(adapter, inputs, device, timings):
    """No argument containing a reference solution may enter source inference or selection."""
    frozen = []
    for x in inputs.split(8):
        x = x.to(device)
        pair = batch_for(torch.cat((x, shift_tokens(x))))
        _, z = elapsed(device, timings, "sources", lambda: steps(adapter, adapter.initial(pair), pair, 8))
        def select():
            za, zb = z.chunk(2)
            a = za[..., 2:11].float().softmax(-1)
            b = zb[..., 2:11].float().softmax(-1).roll(-1,dims=-1)
            return torch.stack(proposals(a, b, x == 1), dim=1).to(torch.uint8).cpu()
        frozen.append(elapsed(device, timings, "selection", select))
    return torch.cat(frozen)


def decode_selection(frozen):
    a,b,ma,mb = frozen.unbind(1)
    return a.long(), b.long(), ma.bool(), mb.bool()


def givens_screen(x, proposed):
    pos=torch.arange(81,device=x.device)
    row=pos//9
    col=pos%9
    box=(row//3)*3+col//3
    peer=(row[:,None]==row[None]) | (col[:,None]==col[None]) | (box[:,None]==box[None])
    duplicate=(proposed[:,:,None]==x[:,None,:]) & (x[:,None,:]>=2) & peer
    return ~duplicate.any(-1)


def base_messages(x, frozen):
    a,b,ma,mb=decode_selection(frozen)
    selected=ma|mb
    source=torch.where(ma,a,b)
    sparse=torch.where(selected,source,x)
    screened=torch.where(selected & givens_screen(x,source),source,x)
    return dict(empty=x,sparse_joint=sparse,givens_screen=screened)


def oracle_messages(x, y, frozen):
    a,b,ma,mb=decode_selection(frozen)
    clean_a=ma & (a==y)
    clean_b=mb & (b==y)
    return dict(oracle_clean_joint=torch.where(clean_a,a,torch.where(clean_b,b,x)),
                oracle_clean_A=torch.where(clean_a,a,x),
                oracle_clean_B=torch.where(clean_b,b,x),
                oracle_fill=torch.where(ma|mb,y,x))


@torch.inference_mode()
def receive(adapter, written, original):
    presented=batch_for(written)
    carry,_=steps(adapter,adapter.initial(presented),presented,4)
    _,z=steps(adapter,carry,batch_for(original),8)
    return z.argmax(-1)


def make_rows(ids, x, y, frozen, messages, predictions):
    a,b,ma,mb=decode_selection(frozen)
    selected=ma|mb
    assert not (ma&mb).any() and not (selected & (x!=1)).any()
    source=torch.where(ma,a,b)
    removed=(messages["sparse_joint"]!=messages["givens_screen"])
    assert not (removed & (source==y)).any(), "Local screen rejected a correct legal digit"
    rows=[dict(id=k,proposed_A=int(sa.sum()),proposed_B=int(sb.sum()),
               correct_A=int((sa&(va==truth)).sum()),correct_B=int((sb&(vb==truth)).sum()),
               rejected_givens_screen=int(rej.sum()),arms={})
          for k,sa,sb,va,vb,truth,rej in zip(ids,ma,mb,a,b,y,removed)]
    for name,pred in predictions.items():
        message=messages[name]
        wrote=(message!=x)
        assert not (wrote & ~selected).any()
        if name in ORACLES:
            assert not (wrote & (message!=y)).any()
        exact=(pred==y).all(1)
        assert torch.equal(certified(pred,x),exact)
        for i,row in enumerate(rows):
            item=dict(written=int(wrote[i].sum()),written_correct=int((wrote[i] & (message[i]==y[i])).sum()),
                      exact=bool(exact[i]),cells_correct=int((pred[i]==y[i]).sum()))
            for ref in ("empty","sparse_joint"):
                other=predictions[ref][i]
                item["changed_vs_"+ref]=int((pred[i]!=other).sum())
                item["gained_cells_vs_"+ref]=int(((pred[i]==y[i])&(other!=y[i])).sum())
                item["lost_cells_vs_"+ref]=int(((pred[i]!=y[i])&(other==y[i])).sum())
                if torch.equal(message[i],messages[ref][i]):
                    assert torch.equal(pred[i],other), "Identical messages produced different predictions"
            row["arms"][name]=item
    return rows


def summarize(rows):
    comparisons=[("oracle_clean_joint",other) for other in
                 ("sparse_joint","empty","oracle_clean_A","oracle_clean_B")]
    comparisons += [("oracle_fill","oracle_clean_joint"),("givens_screen","sparse_joint")]
    out={}
    for name,other in comparisons:
        a=[r["arms"][name]["exact"] for r in rows]
        b=[r["arms"][other]["exact"] for r in rows]
        out[name+"_vs_"+other]=dict(gains=sum(v and not w for v,w in zip(a,b)),
                                     losses=sum(w and not v for v,w in zip(a,b)))
    return dict(comparisons=out,arms={name:dict(exact=sum(r["arms"][name]["exact"] for r in rows),
                active=sum(r["arms"][name]["written"]>0 for r in rows),
                written=sum(r["arms"][name]["written"] for r in rows),
                correct=sum(r["arms"][name]["written_correct"] for r in rows))
                for name in BASE+ORACLES})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("weights","config","data","out"):
        p.add_argument("--"+k,type=Path,required=True)
    args=p.parse_args()
    manifest=json.loads((HERE/"manifest.json").read_text())
    assert sha(args.weights)==WEIGHT_SHA and sha(args.data)==manifest["data_sha"]
    records=json.loads(args.data.read_text())
    ids=[r["id"] for r in records]
    assert ids==manifest["ids"] and len(set(ids))==512
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=torch.device("cuda")
    adapter=load_adapter(args.weights,args.config,device)
    inputs=torch.tensor([r["board"] for r in records])+1
    timings={}
    start=time.perf_counter()
    frozen=freeze(adapter,inputs,device,timings)
    frozen_sha=hashlib.sha256(frozen.numpy().tobytes()).hexdigest()
    print("Source selection locked for all parents",len(ids),frozen_sha,flush=True)
    # The first read of any solution field follows the freeze and digest of the complete batch.
    targets=torch.tensor([r["solution"] for r in records])+1
    rows=[]
    for offset in range(0,len(ids),8):
        sl=slice(offset,offset+8)
        x,y,selection=inputs[sl],targets[sl],frozen[sl]
        messages=elapsed(torch.device("cpu"),timings,"label_free_messages",lambda:base_messages(x,selection))
        messages.update(elapsed(torch.device("cpu"),timings,"oracle_messages",lambda:oracle_messages(x,y,selection)))
        original=x.to(device)
        predictions={}
        for name,msg in messages.items():
            board=msg.to(device)
            out=elapsed(device,timings,name,lambda:receive(adapter,board,original))
            predictions[name]=out.cpu()
        rows.extend(make_rows(ids[sl],x,y,selection,messages,predictions))
        if len(rows)%64==0:
            print("scored",len(rows),flush=True)
    assert frozen_sha==hashlib.sha256(frozen.numpy().tobytes()).hexdigest()
    summary=summarize(rows)
    out=dict(rows=rows,summary=summary,timings=timings,wall_seconds=time.perf_counter()-start,
             frozen_sha256=frozen_sha,frozen_encoding="uint8 parent x [token_A,token_B,mask_A,mask_B] x 81 in manifest order",
             weights_sha=sha(args.weights),data_sha=sha(args.data),config_sha=sha(args.config),
             protocol_sha=sha(HERE/"channel_audit.md"),source_sha=sha(Path(__file__)),handoff_source_sha=sha(HERE/"handoff.py"),
             torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),peak_bytes=torch.cuda.max_memory_allocated(),
             batch_parents=8,deployable=BASE,oracle_only=ORACLES,shared_source_macros_per_parent=16,recipient_macros=12)
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"channel_audit.json").write_text(json.dumps(out,separators=(",",":"))+"\n")
    print(summary,flush=True)


if __name__=="__main__":
    main()
