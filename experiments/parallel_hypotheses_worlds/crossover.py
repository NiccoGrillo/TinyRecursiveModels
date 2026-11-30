"""Swap the two memory arrays independently across certified alternative worlds."""
import argparse
import json
from pathlib import Path
import time
import torch
from native import batch_for, duplicate, example, load_adapter, score, sha, State, steps

@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=torch.device(args.device)
    assert sha(args.data)==json.loads(args.manifest.read_text())["pairs_sha256"]
    assert sha(args.weights)=="533999676a1d44bdb84205461b55ecf1719f238cad2c2af699de78128e3dbf7f"
    adapter=load_adapter(args.weights,args.config,device)
    rows=[]; t=time.perf_counter()
    for row in json.loads(args.data.read_text()):
        base,x,y,p=example(row,device)
        b0,b=batch_for(base),batch_for(x)
        init=adapter.initial(b)
        warm,logits=steps(adapter,adapter.initial(b0),b0,8)
        parent=duplicate(warm)
        keep=(logits[0,p].argmax()==x[:,p])[:,None,None]
        cold8,z8=steps(adapter,init,b,8)
        donor,z12=steps(adapter,cold8,b,4)
        compared={}
        def record(name,z):
            target=score(z,y,base,p)
            compared[name]=dict(target=target['exact'],opposing=z.argmax(-1).eq(y.flip([0])).all(1).tolist(),
                                changed_correct=target['changed_correct'],far_correct=target['far_correct'])
        record('cold8',z8);record('cold12',z12)
        h,l=donor.z_H,donor.z_L
        swapped=h.flip([0]).float()
        normmatched=(swapped*h.float().norm(dim=-1,keepdim=True)/swapped.norm(dim=-1,keepdim=True).clamp_min(1e-8)).to(h.dtype)
        for name,state in (('same',donor),('swap_H',State(h.flip([0]),l)),('swap_L',State(h,l.flip([0]))),
                           ('swap_both',State(h.flip([0]),l.flip([0]))),('swap_H_norm',State(normmatched,l)),
                           ('warm',parent),('reset_H',State(init.z_H,parent.z_L)),('reset_L',State(parent.z_H,init.z_L)),
                           ('hard',State(torch.where(keep,parent.z_H,init.z_H),torch.where(keep,parent.z_L,init.z_L)))):
            _,z=steps(adapter,state,b,8);record(name,z)
        assert not any(all(r["target"]) and all(r["opposing"]) for r in compared.values())
        rows.append(dict(id=row['id'],pivot=p,outcomes=compared))
        if len(rows)%32==0:print("processed",len(rows),flush=True)
    args.out.write_text(json.dumps(dict(rows=rows,seconds=time.perf_counter()-t,
        data_sha=sha(args.data),weight_sha=sha(args.weights),source_sha=sha(Path(__file__)),
        torch=str(torch.__version__),device=torch.cuda.get_device_name()),separators=(',',':'))+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','manifest','weights','config','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cuda');run(p.parse_args())
