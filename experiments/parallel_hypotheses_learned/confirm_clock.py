"""Interleaved fresh-parent latency comparison with fixed policies and sender ablation."""
import argparse
import json
import random
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.parallel_hypotheses_worlds.native import batch_for, load_adapter, sha
from .strong import StrongReasoner
from .train import HERE, SEEDS, atomic


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    for k in ("weights","config","runs","fresh","out"):
        p.add_argument("--"+k,required=True,type=Path)
    a = p.parse_args()
    assert sha(a.fresh)==json.loads((HERE/"clock-manifest.json").read_text())["file_sha256"]
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    native = load_adapter(a.weights,a.config,device)
    policies,hashes = {},{}
    for arm in ("communicate","selector"):
        folder = a.runs/f"worlds-5dfa1a0-sudoku-{arm}"
        folder = folder/(folder/"submission.txt").read_text().strip()
        for seed in SEEDS:
            key = f"{arm}-{seed}"
            model = StrongReasoner(load_adapter(a.weights,a.config,device),arm,frozen_adapter=native)
            ck = folder/f"seed-{seed}.pt"
            model.load_trainable(torch.load(ck,map_location="cpu",weights_only=True))
            model.eval()
            hashes[key] = sha(ck)
            policies[key] = (model,"aligned")
            if arm=="communicate":
                policies[f"self-{seed}"] = (model,"self")
    def run(key,x):
        if key in policies:
            model,mode = policies[key]
            return model(x,intervention=mode)["logits"]
        b = batch_for(x)
        st = native.initial(b)
        for _ in range(int(key)):
            st,z = native.step(st,b)
        return z
    keys = ["5","6","7","8"]+list(policies)
    rows = {}
    with np.load(a.fresh,allow_pickle=False) as f:
        for split in ("dev","ood"):
            x,y = [torch.as_tensor(f[split+"_"+k],device=device,dtype=torch.long) for k in ("x","y")]
            ids = f[split+"_ids"].tolist()
            rows[split] = []
            for i in range(0,len(x),8):
                correct = {k:(run(k,x[i:i+8]).argmax(-1)==y[i:i+8]).all(1).tolist() for k in keys}
                rows[split].extend(dict(id=uid,exact={k:v[j] for k,v in correct.items()}) for j,uid in enumerate(ids[i:i+8]))
    times = {k:[] for k in keys}
    order = list(keys)
    rng = random.Random(506)
    for rep in range(25):
        rng.shuffle(order)
        batch = x[8*rep:8*rep+8]
        for k in order:
            torch.cuda.synchronize()
            t = perf_counter()
            run(k,batch)
            torch.cuda.synchronize()
            if rep:
                times[k].append(1000*(perf_counter()-t))
    atomic(a.out/"confirm.json",dict(rows=rows,samples_ms=times,median_ms={k:statistics.median(v) for k,v in times.items()},
           checkpoints=hashes,device=torch.cuda.get_device_name(),fresh_sha=sha(a.fresh),weights_sha=sha(a.weights)))


if __name__=="__main__":
    main()
