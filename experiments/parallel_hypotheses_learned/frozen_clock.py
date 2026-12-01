"""Secondary depth and latency control on the fresh Sudoku cohort."""
import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from experiments.parallel_hypotheses_worlds.native import batch_for, load_adapter, sha
from .train import HERE, atomic


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    for key in ("weights","config","fresh","out"):
        p.add_argument("--"+key,type=Path,required=True)
    a = p.parse_args()
    assert sha(a.fresh) == json.loads((HERE/"fresh-manifest.json").read_text())["file_sha256"]
    assert sha(a.weights) == "533999676a1d44bdb84205461b55ecf1719f238cad2c2af699de78128e3dbf7f"
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    native = load_adapter(a.weights,a.config,torch.device("cuda"))
    clocks = (6,8,10,16)
    rows, timings = {}, {}
    with np.load(a.fresh,allow_pickle=False) as data:
        for split in ("dev","ood"):
            x,y = [torch.as_tensor(data[split+"_"+key],device="cuda",dtype=torch.long) for key in ("x","y")]
            rows[split] = []
            for i in range(0,len(x),8):
                b = batch_for(x[i:i+8])
                state = native.initial(b)
                exact = {}
                for t in range(1,max(clocks)+1):
                    state, logits = native.step(state,b)
                    if t in clocks:
                        exact[t] = (logits.argmax(-1)==y[i:i+8]).all(1).tolist()
                for j,uid in enumerate(data[split+"_ids"][i:i+8]):
                    rows[split].append(dict(id=str(uid),exact={t:exact[t][j] for t in clocks}))
        for n in (1,8):
            b = batch_for(x[:n])
            timings[n] = {}
            for t in clocks:
                samples = []
                for repeat in range(13):
                    torch.cuda.synchronize()
                    start = perf_counter()
                    s = native.initial(b)
                    for _ in range(t):
                        s,_ = native.step(s,b)
                    torch.cuda.synchronize()
                    if repeat:
                        samples.append((perf_counter()-start)*1000)
                timings[n][t] = statistics.median(samples)
    atomic(a.out/"reference.json",dict(rows=rows,latency_ms=timings,data_sha=sha(a.fresh),
                                      device=torch.cuda.get_device_name(),torch=str(torch.__version__)))


if __name__ == "__main__":
    main()
