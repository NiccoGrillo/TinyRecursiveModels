"""Registered interpolation and paired inference for the fixed-checkpoint confirmation."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .analyze import SEEDS, paired


def summarize(data):
    ms = data["median_ms"]
    clocks = list("5678")
    if sorted(clocks,key=lambda c:ms[c])!=clocks:
        raise ValueError("Native clocks are not ordered in latency")
    result = dict(median_ms=ms)
    for split,rows in data["rows"].items():
        def exact(k):
            return np.asarray([r["exact"][k] for r in rows],dtype=float)
        differences, mixes, own, selector, seven = [],[],[],[],[]
        for seed in SEEDS:
            peer = f"communicate-{seed}"
            solo = f"self-{seed}"
            aligned = exact(peer)
            own.append(aligned-exact(solo))
            selector.append(aligned-exact(f"selector-{seed}"))
            seven.append(aligned-exact("7"))
            for i,j in zip(clocks,clocks[1:]):
                if ms[i]<=ms[peer]<=ms[j]:
                    alpha = (ms[peer]-ms[i])/(ms[j]-ms[i])
                    differences.append(aligned-(1-alpha)*exact(i)-alpha*exact(j))
                    mixes.append(dict(seed=seed,lo=i,hi=j,fraction=alpha))
                    break
        idx = np.random.default_rng(8117).integers(len(rows),size=(5000,len(rows)))
        diff = paired(np.stack(differences),idx) if len(differences)==len(SEEDS) else None
        self_control = paired(np.stack(own),idx)
        result[split] = dict(counts={k:int(exact(k).sum()) for k in ms},mixes=mixes,paired=diff,
                             self_control=self_control,selector=paired(np.stack(selector),idx),
                             seven=paired(np.stack(seven),idx),
                             latency_gate=bool(diff and diff["mean"]>=.02 and diff["interval95"][0]>0 and min(diff["by_seed"])>0),
                             peer_gate=self_control["interval95"][0]>0)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("archive",type=Path)
    a = p.parse_args()
    raw=a.raw.read_bytes()
    data=json.loads(raw)
    for arm in ("communicate","selector"):
        for seed in SEEDS:
            with gzip.open(a.archive/f"sudoku-{arm}-seed-{seed}.json.gz","rt") as f:
                assert json.load(f)["checkpoint_sha"]==data["checkpoints"][f"{arm}-{seed}"]
    (a.archive/"confirm-summary.json").write_text(json.dumps(summarize(data),indent=2)+"\n")
    (a.archive/"confirm.json.gz").write_bytes(gzip.compress(raw,mtime=0))
