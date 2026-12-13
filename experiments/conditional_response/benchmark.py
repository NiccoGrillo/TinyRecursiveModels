"""Synchronized local latency of complete batch-eight policies."""
import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch

from experiments.anchor_revision.trm_data import batch_for, parser, setup
from experiments.decision_stability.model import sha256
from .forecast import reload_heads
from .reader import solve
from .trajectories import macro, prepare, release
from .evaluate import selectors


@torch.inference_mode()
def main():
    args = parser().parse_args()
    model, base = setup(args)
    torch.set_num_threads(2)
    lock = json.loads((args.out/"frozen.json").read_text())
    assert sha256(args.out/"heads.pt") == lock["checkpoint"]
    heads, _ = reload_heads(args.out)
    head = heads[lock["selected"]["probe"]]
    def run(x, arm):
        if arm == "probe":
            return solve(model, head, x, args.device)[0]
        if arm == "selector":
            _, batch, first, private, _ = prepare(model, x, args.device)
            state, _, repeated = release(model, first, private, batch)
            return selectors(model, state, repeated, torch.tensor(x))["selector"]
        b = batch_for(x,args.device)
        _, z = macro(model,model.initial(b),b,int(arm))
        return z.argmax(-1).cpu()

    clock = {k:[] for k in ("12","13","16","selector","probe")}
    rng = np.random.default_rng(187)
    for i in range(-1,12):
        start = (i+1)*args.batch
        x = base["cal_x"][start:start+args.batch]
        for arm in rng.permutation(list(clock)):
            if args.device=="mps":
                torch.mps.synchronize()
            t = perf_counter()
            run(x, arm)
            ms = (perf_counter()-t)*1000
            if i>=0:
                clock[arm].append(ms)
    meta = dict(source=sha256(__file__), torch=torch.__version__, device=args.device,
                batch=args.batch, median_ms={k:median(v) for k,v in clock.items()}, ms=clock)
    (args.out/"timing.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(meta["median_ms"])


if __name__=="__main__":
    main()
