"""Use released native solver policies on the same original boards as the synthesis tests."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from experiments.parallel_hypotheses_worlds.capability import digest, infiloop, fprm


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("data", "release", "weights", "config", "out"):
        p.add_argument("--" + key, type=Path, required=key != "config")
    p.add_argument("--family", choices=["infiloop", "fprm"], required=True)
    p.add_argument("--shard", type=int, choices=(0,1))
    args = p.parse_args()
    assert digest(args.data) == json.loads(Path(__file__).with_name("manifest.json").read_text())["data_sha"]
    rows = json.loads(args.data.read_text())
    assert len(rows) == 512
    if args.shard is not None:
        rows = rows[256*args.shard:256*(args.shard+1)]
    inputs = np.array([r["board"] for r in rows]) + 1
    truth = np.array([r["solution"] for r in rows]) + 1
    torch.set_num_threads(4)
    t = time.perf_counter()
    results, meta = (infiloop if args.family == "infiloop" else fprm)(args, inputs, truth)
    assert len(results) == len(rows)
    args.out.write_text(json.dumps(dict(rows=[dict(id=r["id"], **v) for r,v in zip(rows,results)],
        seconds=time.perf_counter()-t, family=args.family, native=meta,
        weights_sha=digest(args.weights), data_sha=digest(args.data)), separators=(",",":"))+"\n")
