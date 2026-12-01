"""Matched natural-task training, held-out evaluation, and sender interventions."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from experiments.parallel_hypotheses_worlds.native import load_adapter,sha
from .model import ARMS,LearnedReasoner

HERE=Path(__file__).resolve().parent
SEEDS=(17,43,107)
BATCH=8


def read_data(path,task):
    data=np.load(path,allow_pickle=False)
    expected=(json.loads((HERE/'sudoku-manifest.json').read_text())['file_sha256']
              if task=='sudoku' else '4dc0f91a7b77d65ad94b7e3d466225ba15b46ab0e99dbd8154fc3c54369c8d87')
    assert sha(path)==expected
    splits={}
    for name in ('train','cal','dev','ood'):
        src='train' if task=='maze' and name=='cal' else name
        sl=slice(-256,None) if task=='maze' and name=='cal' else slice(None,-256) if task=='maze' and name=='train' else slice(None)
        x,y=[torch.tensor(data[src+'_'+k][sl],device='cuda',dtype=torch.long) for k in ('x','y')]
        weight=(x==1).float() if task=='sudoku' else torch.where(x==2,.25,1.)
        splits[name]=(x,y,weight,data[src+'_ids'][sl].tolist())
    ids=[i for split in splits.values() for i in split[-1]]
    assert len(ids)==len(set(ids))
    return splits


def loss(logits,y,w):
    ce=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='none').reshape_as(w)
    return (ce*w).sum()/w.sum()


def make(args,seed):
    torch.manual_seed(seed)
    adapter=load_adapter(args.weights,args.config,torch.device('cuda'))
    return LearnedReasoner(adapter,args.arm,warm=6,pre=1,post=1,rank=4,slots=4,width=32)


@torch.no_grad()
def evaluate(model,data,limit=None,intervene=False):
    model.eval()
    x,y,w,ids=data; n=len(x) if limit is None else min(limit,len(x))
    out=[]; total=0.; mass=0.;start=perf_counter()
    for l in range(0,n,BATCH):
        m=min(n,l+BATCH);xx=x[l:m];yy=y[l:m];ww=w[l:m]
        warm=model.warm_start(xx)
        z=model(xx,warm_state=warm)
        pred=z['logits'].argmax(-1);pre=z['pre_logits'].argmax(-1);post=z['branch_logits'].argmax(-1)
        gt=yy[:,None]
        both=(post==gt).all(-1);before=(pre==gt).all(-1)
        total+=float(loss(z['logits'],yy,ww)*ww.sum());mass+=float(ww.sum())
        diagnostics={}
        if intervene:
            for k in ('zero','self','donor'):
                alt=model(xx,k,donor_index=torch.arange(len(xx),device=xx.device).roll(1) if k=='donor' else None,warm_state=warm)
                a=alt['logits'].argmax(-1)
                diagnostics[k]=torch.stack(((a==yy).all(1),(a!=pred).any(1)),1).cpu().tolist()
        for j in range(m-l):
            out.append(dict(id=ids[l+j],exact=bool((pred[j]==yy[j]).all()),cell= int((pred[j]==yy[j]).sum()),
                focus_correct=int(((pred[j]==yy[j]) & (ww[j]==1)).sum()),focus=int((ww[j]==1).sum()),
                pre_exact=before[j].tolist(),branch_exact=both[j].tolist(),choice=int(z['choice'][j]),
                distinct=bool((post[j,0]!=post[j,-1]).any()),residual=float(z['write_norm']),
                interventions={k:dict(exact=bool(v[j][0]),changed=bool(v[j][1])) for k,v in diagnostics.items()}))
    return dict(rows=out,n=n,exact=sum(r['exact'] for r in out),ce=total/mass,seconds=perf_counter()-start)


def fit(args,data,seed,lr,steps,report_every):
    model=make(args,seed);params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=.01)
    rng=torch.Generator().manual_seed(seed+13861);x,y,w,_=data['train'];history=[];recent=[];start=perf_counter();first={}
    for step in range(1,steps+1):
        model.train();i=torch.randint(len(x),(BATCH,),generator=rng)
        z=model(x[i]);obj=loss(z['logits'],y[i],w[i])
        opt.zero_grad(set_to_none=True);obj.backward()
        if step==1:
            first={k:float(p.grad.detach().norm()) if p.grad is not None else None
                   for k,p in model.named_parameters() if p.requires_grad}
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();recent.append(float(obj.detach()))
        if step%report_every==0 or step==steps:
            score=evaluate(model,data['cal'],128)
            history.append(dict(step=step,cal_exact=score['exact'],cal_ce=score['ce'],avg_train_ce=float(np.mean(recent)),seconds=perf_counter()-start))
            recent=[];print(seed,lr,history[-1],flush=True)
    return model,dict(seed=seed,lr=lr,history=history,first_gradients=first,
                      trainable=sum(p.numel() for p in params),seconds=perf_counter()-start)


def atomic(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,separators=(',',':'))+'\n');tmp.replace(path)


def main():
    p=argparse.ArgumentParser()
    for k in ('data','config','weights','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--task',choices=('maze','sudoku'),required=True)
    p.add_argument('--arm',choices=ARMS,required=True)
    a=p.parse_args();torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if a.task=='sudoku':assert sha(a.weights)=='533999676a1d44bdb84205461b55ecf1719f238cad2c2af699de78128e3dbf7f'
    else:assert sha(a.weights)==json.loads(a.weights.with_name('prep.json').read_text())['best_sha']
    data=read_data(a.data,a.task);a.out.mkdir(parents=True,exist_ok=True)
    rates=(.0003,.001);trials=[];start=perf_counter()
    for lr in rates:
        model,stats=fit(a,data,17,lr,64,64);trials.append(stats);del model
    chosen=max(trials,key=lambda t:(t['history'][-1]['cal_exact'],-t['history'][-1]['cal_ce']))['lr']
    atomic(a.out/'tuning.json',dict(trials=trials,chosen=chosen))
    for seed in SEEDS:
        model,stats=fit(a,data,seed,chosen,384,64);model.eval()
        ck=a.out/f'seed-{seed}.pt';torch.save(model.trainable_state(),ck)
        held={s:evaluate(model,data[s],intervene=a.arm=='communicate') for s in ('dev','ood')}
        stats.update(held=held,checkpoint_sha=sha(ck),macro_work=model.macro_work,serial_depth=model.serial_depth)
        atomic(a.out/f'seed-{seed}.json',stats);del model
    atomic(a.out/'result.json',dict(task=a.task,arm=a.arm,seeds=SEEDS,lr=chosen,
        weights_sha=sha(a.weights),data_sha=sha(a.data),config_sha=sha(a.config),code_sha=sha(Path(__file__)),
        torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),peak_bytes=torch.cuda.max_memory_allocated(),
        seconds=perf_counter()-start))


if __name__=='__main__':main()
