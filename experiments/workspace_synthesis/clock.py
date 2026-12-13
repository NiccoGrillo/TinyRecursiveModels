"""Live GH200 calibration timing. No fitting and no references as solver inputs."""
from statistics import median
from time import perf_counter

import numpy as np
import torch

from experiments.anchor_revision.trm_data import setup
from experiments.continuation_value.roll import active_prefix,best,fork,history,prefix
from experiments.continuation_value.deploy import run
from experiments.decision_stability.model import sha256
from .bank import options,atomic
from .model import WorkspaceWrite,batch,inject,read


@torch.no_grad()
def solve(model,writer,x):
    state,z6,p4,p6,ready = prefix(model,x,"cuda")
    output = z6.argmax(-1).cpu()
    if ready.all():
        return output
    ax,s6,a4,a6 = active_prefix(model,x,state,p4,p6,ready,"cuda")
    s8,features,c8,y8 = fork(model,ax,s6,a4,a6,"cuda")
    n = len(ax)
    t = torch.as_tensor(ax,device="cuda")
    obs = dict(x=t,h=s8.z_H.unflatten(0,(n,3)),l=s8.z_L.unflatten(0,(n,3)),
               past_h=s6.z_H,past_l=s6.z_L,c8=c8.cuda())
    base,delta = writer(obs)
    b = batch(t)
    st,z,_ = inject(model,base,b,delta)
    conf,i = obs["c8"].max(1)
    pred = y8.cuda()[torch.arange(n,device="cuda"),i]
    blank = t==1
    for step in range(9,15):
        if step>9:
            st,z = model.step(st,b)
        c = (read(z)[...,2:].amax(-1)*blank).sum(-1)/blank.sum(-1)
        pred = torch.where((c>conf)[:,None],z.argmax(-1),pred)
        conf = torch.maximum(conf,c)
    output[~ready] = pred.cpu()
    return output


@torch.no_grad()
def main():
    args = options()
    model,base = setup(args)
    writer = WorkspaceWrite(model.config.hidden_size,"bound").cuda()
    path = args.bank.parent/args.arm/"seed-17.pt"
    writer.load_state_dict(torch.load(path,weights_only=True,map_location="cuda"))
    arms = ["bound","serial","equal","confidence"]
    times = {k:[] for k in arms}
    rng = np.random.default_rng(1313)
    for rep in range(3):
        for i in range(0,256,32):
            x = base["cal_x"][i:i+32]
            for arm in rng.permutation(arms):
                torch.cuda.synchronize()
                start = perf_counter()
                if arm=="bound":
                    solve(model,writer,x)
                else:
                    run(model,None,x,"cuda",arm)
                torch.cuda.synchronize()
                if rep:
                    times[arm].append(1000*(perf_counter()-start))
    # Replay the deployed writer on the same input batch order as the cached evaluation.
    with np.load(args.fresh,allow_pickle=False) as fresh:
        x = fresh["x"]
        predictions = torch.cat([solve(model,writer,x[i:i+32]) for i in range(0,len(x),32)])
        counts = (predictions==torch.tensor(fresh["y"])).sum(1).tolist()
    report = dict(ms=times,median_ms={k:median(v) for k,v in times.items()},
                  batch=32,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  seed=17,source=sha256(__file__),weights=sha256(path),counts=counts,
                  exact=counts.count(81),peak_cuda=torch.cuda.max_memory_allocated())
    print(report["median_ms"],report["exact"])
    atomic(args.out/"clock.json",report)


if __name__=="__main__":
    main()
