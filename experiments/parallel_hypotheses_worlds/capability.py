"""Evaluate released policies with the two conditioned inputs; solutions enter scoring only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def matrices(rows):
    x=[]; y=[]
    for r in rows:
        for s in r['solutions']:
            a=r['board'].copy(); a[r['pivot']]=s[r['pivot']]
            x.append(a);y.append(s)
    return np.array(x,np.int64)+1,np.array(y,np.int64)+1

def infiloop(args,x,y):
    sys.path.insert(0,str(args.release/'sudoku'))
    import verify
    cfg=SimpleNamespace(checkpoint=str(args.weights),depths=str(args.release/'sudoku/depths.json'),
        threads=4,device='cuda',dtype='auto',data='',limit=0,batch_size=32,output=str(args.out.with_suffix('.native.json')))
    original=verify.valid_completion
    accepted=set()
    def record(pred,clues):
        result=original(pred,clues)
        for row in clues[result].cpu().tolist():accepted.add(tuple(row))
        return result
    verify.load_split=lambda path,split:(x,y)
    verify.valid_completion=record
    verify.evaluate(cfg)
    bits=[tuple(r) in accepted for r in x.tolist()]
    native=json.loads(Path(cfg.output).read_text())
    assert sum(bits)==native['accepted']==round(native['exact_accuracy']*len(bits))
    return [dict(exact=bool(v)) for v in bits],native

def fprm(args,x,y):
    sys.path.insert(0,str(args.release))
    from evaluate_matched_sudoku import evaluate,model_from_checkpoint
    device=torch.device('cuda')
    model,_=model_from_checkpoint(SimpleNamespace(weights=args.weights,config=args.config,family='fprm'),device)
    result=[]
    for k,(xi,yi) in enumerate(zip(x,y)):
        row=evaluate(model,torch.as_tensor(xi,device=device),torch.as_tensor(yi,device=device),device,float('inf'),True)
        assert row['native_halted']
        valid=[i for i,v in enumerate(row['seconds']) if v<=.75]
        result.append(dict(exact=row['correct'][-1],steps=len(row['seconds']),seconds=row['seconds'][-1],
                           exact_750ms=bool(valid) and row['correct'][valid[-1]],first_readout=row['seconds'][0]))
        if (k+1)%32==0:print(k+1,flush=True)
    return result,{}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','manifest','release','weights','config','out'):p.add_argument('--'+k,type=Path,required=k!='config')
    p.add_argument('--family',choices=['fprm','infiloop'],required=True)
    a=p.parse_args()
    assert digest(a.data)==json.loads(a.manifest.read_text())['pairs_sha256']
    rs=json.loads(a.data.read_text());x,y=matrices(rs)
    assert len(x)==len(set(map(tuple,x)))==316
    torch.set_num_threads(4);start=time.perf_counter()
    bits,meta=(infiloop if a.family=='infiloop' else fprm)(a,x,y)
    report=[dict(id=r['id'],worlds=bits[2*i:2*i+2]) for i,r in enumerate(rs)]
    a.out.write_text(json.dumps(dict(rows=report,both=sum(all(e['exact'] for e in r['worlds']) for r in report),
        individuals=sum(e['exact'] for e in bits),seconds=time.perf_counter()-start,family=a.family,
        native=meta,weights_sha256=digest(a.weights),data_sha256=digest(a.data),device=torch.cuda.get_device_name(),
        torch=str(torch.__version__)),separators=(',',':'))+'\n')
