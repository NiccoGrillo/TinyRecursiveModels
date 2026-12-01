"""Frozen native ceilings at defined clocks and timing of learned policies outside instrumentation."""
import argparse,json,statistics,time
from pathlib import Path
import torch
from experiments.parallel_hypotheses_worlds.native import load_adapter,batch_for,sha
from .model import ARMS,LearnedReasoner
from .train import read_data


@torch.no_grad()
def run(a):
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    data=read_data(a.data,a.task);dev=torch.device('cuda')
    native=load_adapter(a.weights,a.config,dev)
    refs={}
    for split in ('dev','ood'):
        x,y,_,ids=data[split];rows=[]
        for l in range(0,len(x),8):
            b=batch_for(x[l:l+8]);state=native.initial(b);exact={}
            for k in range(1,17):
                state,z=native.step(state,b)
                if k in (6,8,10,16):exact[k]=(z.argmax(-1)==y[l:l+8]).all(1).tolist()
            rows.extend(dict(id=ids[l+j],exact={k:v[j] for k,v in exact.items()}) for j in range(len(exact[6])))
        refs[split]=rows
    latency={}
    for arm in ARMS:
        bundle=a.runs/f'worlds-e84d70d-{a.task}-{arm}'
        jid=(bundle/'submission.txt').read_text().strip()
        ck=bundle/jid/'seed-17.pt'
        model=LearnedReasoner(load_adapter(a.weights,a.config,dev),arm,warm=6).eval();model.load_trainable(torch.load(ck,map_location='cpu',weights_only=True))
        latency[arm]={}
        for size in (1,8):
            x=data['dev'][0][:size];model(x);torch.cuda.synchronize()
            samples=[]
            for _ in range(12):
                t=time.perf_counter();model(x);torch.cuda.synchronize();samples.append((time.perf_counter()-t)*1000)
            latency[arm][size]=dict(batch_median_ms=statistics.median(samples),samples_ms=samples)
    (a.out/'reference.json').write_text(json.dumps(dict(rows=refs,latency=latency,data_sha=sha(a.data),weights_sha=sha(a.weights)))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','config','weights','runs','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--task',required=True);run(p.parse_args())
