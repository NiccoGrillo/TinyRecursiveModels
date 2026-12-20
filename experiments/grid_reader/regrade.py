"""Independently grade every raw puzzle, untouched candidate and selected output."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .report import HERE, N, read, require, sha


def regrade(test, choices):
    job = HERE/"evidence/jobs/9703656"
    stored = read(job/"done.json")
    split = read(HERE/"cohort.json")
    require(sha(test) == split["files"]["fresh"] and sha(choices) == stored["locked"]
            and sha(job/"flags.npz") == stored["flags"], "input hashes")
    with np.load(test, allow_pickle=False) as t:
        ids = t["ids"]
        require(hashlib.sha256("".join(ids).encode()).hexdigest() == split["order"], "order")
        y = t["y"]
        require(y.shape == (N, 81) and ((t["x"] == 1) | (t["x"] == y)).all(), "targets")
    with np.load(choices, allow_pickle=False) as d, np.load(job/"flags.npz", allow_pickle=False) as f:
        answer = d["grids"]
        require(answer.shape == (N, 9, 81), "predictions")
        equal = ~np.any(answer != y[:, None, :], axis=2)
        require(np.array_equal(equal, f["hits"]), "grid hits")
        count = {}
        selected = {}
        for k in sorted(set(d.files)-{"grids"}):
            if k.startswith("serial"):
                result = d[k]
            else:
                index = d[k]
                require(np.array_equal(index, f["index_"+k]), "choice index")
                result = answer[np.arange(N), index]
            selected[k] = result
            flags = ~np.any(result != y, axis=1)
            require(np.array_equal(flags, f[k]), k)
            count[k] = int(flags.sum())
    mixed = equal.any(1) & ~equal.all(1)
    errors = ~equal.any(1)
    return dict(job=job.name, test=sha(test), choices=sha(choices), raw_grids=int(equal.size),
                counts=count, mixed=int(mixed.sum()), missing=int(errors.sum()),
                wrong_answers_different_from_mean={
                    k: int(np.sum(errors & (v != selected["mean"]).any(1)))
                    for k, v in selected.items() if not k.startswith("serial")})


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("test", type=Path)
    arg.add_argument("choices", type=Path)
    cfg = arg.parse_args()
    print(json.dumps(regrade(cfg.test, cfg.choices), indent=2))
