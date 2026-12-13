"""Live compacted execution, label-free timing, and audit of hypothetical outcomes."""
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch

from experiments.anchor_revision.trm_data import parser, setup
from experiments.conditional_response.reader import top_set
from experiments.conditional_response.trajectories import macro
from experiments.decision_stability.model import sha256
from .learn import load, records, restore
from .roll import (active_prefix, alternatives, best, fork, gather_state, history,
                   prefix, view, HERE)


def run(model, net, x, device, arm, check=False):
    state, z6, p4, p6, ready = prefix(model,x,device)
    final = z6.argmax(-1).cpu()
    if ready.all():
        return final, ready, None
    ax, s6, a4, a6 = active_prefix(model,x,state,p4,p6,ready,device)
    n = len(ax)
    choice = None
    if arm=="serial":
        c = view(z6,x)[1][~ready]
        scores, grids = history(model,s6,ax,device,12)
        _, output = best(torch.cat((c[:,None],scores),1),torch.cat((final[~ready,None],grids),1))
    else:
        state8, data, c8, y8 = fork(model,ax,s6,a4,a6,device,resets=arm=="reset")
        if arm in ("equal","reset"):
            _,output = alternatives(model,ax,state8,c8,y8,device,length=2)
        else:
            if arm=="confidence":
                choice = c8.argmax(1)
            else:
                choice = net(*records(data,arm))[0].argmax(1)
            idx = (torch.arange(n)*3+choice).to(device)
            chosen = gather_state(state8,idx)
            c,grids = history(model,chosen,ax,device,6)
            _,output = best(torch.cat((c8,c),1),torch.cat((y8,grids),1))
    final[~ready] = output
    if check:
        mask = top_set((a6-a4).abs().sum(-1),torch.as_tensor(ax)==1,torch.zeros(n,dtype=torch.bool))
        if not (mask.sum(-1)==16).all():
            raise ValueError("Degenerate prior-motion reset")
    return final,ready,choice


@torch.inference_mode()
def main():
    args = parser().parse_args()
    torch.set_num_threads(2)
    model, base = setup(args)
    _, ids, data = load(args.out,"fresh")
    fitted = restore(args.out)
    net = fitted["joint-17"]
    with np.load(args.out/"fresh.npz",allow_pickle=False) as io:
        x = io["x"]
    assert sha256(args.out/"fresh.npz") == json.loads((HERE/"cohort.json").read_text())["held_sha"]
    assert ids == json.loads((HERE/"cohort.json").read_text())["ids"]
    scores = net(*records(data,"joint"))[0]
    selected = scores.argmax(1)
    target = data["option_grids"][torch.arange(len(selected)),selected]
    started = perf_counter()
    offset = 0
    errors = []
    for i in range(0,len(ids),args.batch):
        part = slice(i,i+args.batch)
        output, early, choice = run(model,net,x[part],args.device,"joint",check=True)
        assert torch.equal(early,data["ready"][part])
        count = int((~early).sum())
        if count:
            subset = slice(offset,offset+count)
            miss = (output[~early] != target[subset]).any(1) | (choice!=selected[subset])
            errors.extend(np.array(ids[ i:i+args.batch ])[~early.numpy()][miss.numpy()].tolist())
            offset += count
    assert offset == len(selected)
    parity_seconds = perf_counter()-started
    rng = np.random.default_rng(20261213)
    times = {k:[] for k in ("serial","joint","equal","confidence","reset")}
    active = []
    # Calibration only. First batch is a common warm-up and is excluded.
    for i in range(0,len(base["cal_x"]),args.batch):
        part = base["cal_x"][i:i+args.batch]
        counts = []
        for arm in rng.permutation(list(times)):
            if args.device=="mps":
                torch.mps.synchronize()
            then = perf_counter()
            _, ready, _ = run(model,net,part,args.device,arm)
            if args.device=="mps":
                torch.mps.synchronize()
            ms = (perf_counter()-then)*1000
            counts.append(int((~ready).sum()))
            if i:
                times[arm].append(ms)
        assert len(set(counts))==1
        if i:
            active.append(counts[0])
    report = dict(source=sha256(__file__),device=args.device, batch=args.batch, torch=torch.__version__,
                  extracted=sha256(args.out/"fresh-roll.npz"),active=offset, parity_errors=errors,
                  parity_seconds=parity_seconds, compared="joint-17, every active grid and choice, all exits",
                  active_per_timed_batch=active,ms=times,median_ms={k:median(v) for k,v in times.items()},
                  mean_ms={k:float(np.mean(v)) for k,v in times.items()})
    (args.out/"timing.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("live discrepancies",len(errors),"ms",report["median_ms"])
    if errors:
        raise ValueError("Investigate live replay discrepancies before claiming an exact match")


if __name__=="__main__":
    main()
