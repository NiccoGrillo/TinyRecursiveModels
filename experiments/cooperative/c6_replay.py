"""Deployment preflight. Training questions and untrained corrections only."""
from pathlib import Path
import sys
import time
import torch

import c4_train
import c6_evaluate as ev
import c6_mine as mine
import c6_train as fit
from pg_cache import source_bank


def replay(data, pool, expected, run, readers, parents):
    fit.start(run, fit.SEED)
    fit.c3.verify()
    xy, sha, _ = mine.inputs(pool/"cases", 0)
    ev.require(sha == expected, "changed training manifest")
    n = 5
    x = xy[:n*ev.BATCH, 0].contiguous().cuda().long()
    del xy
    source, retry = mine.solvers(data, parents, fit.c3, c4_train.frozen)
    reader = fit.c3.frozen(readers, fit.SEED)
    ev.require(reader.kind == "no_energy" and not reader.training, "changed reader")
    release = fit.released(data).cuda().requires_grad_(False).eval()
    fit.c3.prime(release)
    fits = {}
    for arm in ev.TRAINED:
        base = fit.released(data).eval().requires_grad_(False)
        fit.c3.prime(base)
        net, head = fit.components(base)
        head.gain = .25
        net.eval().requires_grad_(False)
        fits[arm] = base.eval().requires_grad_(False), net["writer"]
    systems = ev.Systems(source, retry, release, reader, fits, source_bank)
    elapsed = []
    for i, batch in enumerate(x.split(ev.BATCH)):
        origin = 530000000 + 100*i
        draws = tuple(origin+j for j in (0,20,40,60))
        torch.cuda.synchronize()
        start = time.monotonic()
        record = ev.shared(systems, batch, draws)
        torch.cuda.synchronize()
        elapsed.append(time.monotonic()-start)
        if i < 2:
            for method in ev.METHODS:
                ev.check_live(record, method, ev.execute(systems, batch, draws, method))
        print("training replay", i, elapsed[-1], flush=True)
    fit.save_json(run/"done.json",dict(job=run.name, code=fit.digest(run/"code.txt"),
        mine=pool.name, manifest_sha=expected, optimizer_steps=0, trained=False,
        methods=list(ev.METHODS), checked_rows=2*ev.BATCH, batch=ev.BATCH,
        seconds=elapsed[1:], peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == "__main__":
    data, pool, sha, run, readers, parents = sys.argv[1:]
    replay(Path(data),Path(pool),sha,Path(run),Path(readers),Path(parents))
