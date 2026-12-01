"""Two supervised CPU baselines for full-input tree maze paths."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class RecurrentCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Conv2d(20,16,3,padding=1)
        self.norm=nn.GroupNorm(4,16)
        self.answer=nn.Conv2d(16,1,1)

    def forward(self,x):
        x=x.reshape(-1,9,9)
        clues=F.one_hot(x-2,4).permute(0,3,1,2).float()
        state=x.new_zeros(len(x),16,9,9,dtype=torch.float32)
        for _ in range(12):
            proposal=F.silu(self.norm(self.local(torch.cat([state,clues],1))))
            state=.5*(state+proposal)
        return self.answer(state).reshape(-1,81).masked_fill(x.reshape(-1,81)==2,-20.)


def rule_bank(x):
    grid=x.reshape(-1,9,9)
    endpoint=(grid>=4)
    rules=[]
    for threshold in range(1,5):
        alive=grid!=2
        for t in range(1,33):
            padded=F.pad(alive.float(),(1,1,1,1))
            count=padded[:,:-2,1:-1]+padded[:,2:,1:-1]+padded[:,1:-1,:-2]+padded[:,1:-1,2:]
            alive=alive & ((count>=threshold)|endpoint)
            if t in (1,4,8,16,32):
                rules.append(alive.flatten(1))
    return torch.stack(rules,-1).float()


class LearnedBank(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits=nn.Parameter(torch.zeros(20))

    def forward(self,bank):
        prob=bank @ self.logits.softmax(-1)
        return torch.logit(prob.clamp(1e-6,1-1e-6))


@torch.no_grad()
def metrics(model,x,y,mask):
    scores=torch.cat([model(part) for part in x.split(32)] )>=0
    truth=(y==3)
    exact=(scores==truth).all(-1)
    def f1(sel):
        tp=int((scores&truth&sel).sum())
        fp=int((scores&~truth&sel).sum())
        fn=int((~scores&truth&sel).sum())
        return 2*tp/(2*tp+fp+fn)
    n=truth.sum(1)
    lengths={}
    for low,high in ((13,19),(20,27),(28,47)):
        eligible=(n>=low)&(n<=high)
        lengths[f"{low}-{high}"]=[int(exact[eligible].sum()),int(eligible.sum())]
    return dict(exact=int(exact.sum()),total=len(y),open_f1=f1(mask),wall_errors=int((scores&~mask).sum()),
                length_bins=lengths,per_board_exact=exact.tolist())


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    z=np.load(args.data,allow_pickle=False)
    data={s:tuple(torch.tensor(z[s+"_"+k]).long() if k!="mask" else torch.tensor(z[s+"_"+k]) for k in ("x","y","mask")) for s in ("train","dev","ood")}
    bank={s:rule_bank(d[0]) for s,d in data.items()}
    results=[]
    for seed in (17,43,107):
        for name in ("bank","cnn"):
            torch.manual_seed(seed)
            rng=torch.Generator().manual_seed(seed+239)
            model=LearnedBank() if name=="bank" else RecurrentCNN()
            opt=torch.optim.Adam(model.parameters(),lr=.1) if name=="bank" else torch.optim.AdamW(model.parameters(),lr=.002)
            x,y,mask=data["train"]
            x=bank["train"] if name=="bank" else x
            stop=200 if name=="bank" else 384
            step=0
            curve=[]
            started=time.perf_counter()
            while step<stop:
                step+=1
                i=torch.randint(len(x),(64 if name=="bank" else 16,),generator=rng)
                pred=model(x[i])
                obj=F.binary_cross_entropy_with_logits(pred[mask[i]],(y[i][mask[i]]==3).float())
                opt.zero_grad()
                obj.backward()
                opt.step()
                if name=="cnn" and step in (192,384,768):
                    m=metrics(model,x[:128],y[:128],mask[:128])
                    curve.append(dict(step=step,open_f1=m["open_f1"],exact=m["exact"]))
                    if step==384 and curve[1]["open_f1"]-curve[0]["open_f1"]>=.02:
                        stop=768
            elapsed=time.perf_counter()-started
            item=dict(seed=seed,name=name,step=step,seconds=elapsed,curve=curve,params=sum(v.numel() for v in model.parameters()))
            for split in ("dev","ood"):
                xx,yy,mm=data[split]
                item[split]=metrics(model,bank[split] if name=="bank" else xx,yy,mm)
            if name=="bank":
                item["rule_weights"]=model.logits.detach().softmax(-1).tolist()
            results.append(item)
            print(seed,name,step,item["dev"]["exact"],item["ood"]["exact"],flush=True)
            args.out.write_text(json.dumps(dict(trials=results,data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),torch=str(torch.__version__),
                  numpy=np.__version__,threads=1),separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
