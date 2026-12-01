"""Exploratory same-device comparison of branch execution and frozen native clocks."""
import argparse
import random
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.parallel_hypotheses_worlds.native import batch_for, load_adapter, sha
from .strong import StrongReasoner
from .train import atomic


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    for k in ("weights","config","ck","fresh","out"):
        p.add_argument("--"+k,required=True,type=Path)
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    native = load_adapter(a.weights,a.config,dev)
    model = StrongReasoner(load_adapter(a.weights,a.config,dev),"communicate",frozen_adapter=native)
    model.load_trainable(torch.load(a.ck,map_location="cpu",weights_only=True))
    model.eval()
    clocks = list(range(4,13))+[16]
    with np.load(a.fresh) as f:
        x,y = [torch.as_tensor(f["ood_"+k],device=dev,dtype=torch.long) for k in ("x","y")]
        ids = f["ood_ids"].tolist()
    rows = []
    for i in range(0,len(x),8):
        b = batch_for(x[i:i+8])
        s = native.initial(b)
        exact = {}
        for t in range(1,17):
            s,z = native.step(s,b)
            if t in clocks:
                exact[t] = (z.argmax(-1)==y[i:i+8]).all(1).tolist()
        comm = (model(x[i:i+8])["logits"].argmax(-1)==y[i:i+8]).all(1).tolist()
        rows.extend(dict(id=u,comm=comm[j],native={t:exact[t][j] for t in clocks}) for j,u in enumerate(ids[i:i+8]))
    labels = [str(t) for t in clocks]+["communicate"]
    timing = {k:[] for k in labels}
    rng = random.Random(506)
    for rep in range(25):
        rng.shuffle(labels)
        inputs = x[8*rep:8*rep+8]
        for label in labels:
            torch.cuda.synchronize()
            start = perf_counter()
            if label=="communicate":
                model(inputs)
            else:
                b = batch_for(inputs)
                s = native.initial(b)
                for _ in range(int(label)):
                    s,_ = native.step(s,b)
            torch.cuda.synchronize()
            if rep:
                timing[label].append(1000*(perf_counter()-start))
    atomic(a.out/"frontier.json",dict(rows=rows,timing_ms=timing,
           median_ms={k:statistics.median(v) for k,v in timing.items()},
           weights_sha=sha(a.weights),checkpoint_sha=sha(a.ck),fresh_sha=sha(a.fresh),gpu=torch.cuda.get_device_name()))


if __name__=="__main__":
    main()
