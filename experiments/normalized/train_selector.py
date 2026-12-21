"""Frozen A3 training on authenticated training panels. See A3_TRAIN.md."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

if __package__:
    from .selection import KINDS, Selector, baseline, choose, complexity, exact_loss
else:
    from selection import KINDS, Selector, baseline, choose, complexity, exact_loss


SEEDS = (17, 53, 107)
UPDATES, RECORD = 9600, 300


def plan(seed):
    if seed not in SEEDS:
        raise ValueError("unregistered solver")
    permutation = np.random.Generator(np.random.PCG64(2145308)).permutation(1000)
    rng = np.random.Generator(np.random.PCG64(410000 + seed))
    draws = np.stack([rng.permutation(permutation[:800]) for _ in range(120)])
    return draws.reshape(12, 10, 800).transpose(0, 2, 1).reshape(UPDATES, 10), permutation[800:]


def learning_rate(step):
    if not 1 <= step <= UPDATES:
        raise ValueError("invalid update")
    if step <= 400:
        return .001*step/400
    return .00008 + .00046*(1 + math.cos(math.pi*(step-400)/(UPDATES-400)))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def batch(data, checkpoint, index):
    x, ref, grids, energy = data
    return x[index], ref[index], grids[checkpoint, index], energy[checkpoint, index]


def write(path, result):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@torch.no_grad()
def diagnostic(model, data, reserved, path):
    """One final pass. Keys (checkpoint,layout) are retained for paired analysis."""
    choices, truths, matched, cheap = [], [], [], []
    for c in range(10):
        for rows in reserved.split(10):
            x, ref, g, e = batch(data, c, rows)
            chosen, start, clock = choose(model(x, g, e), g)
            choices.append(clock*8+start)
            truths.append((g == ref[:, None, None]).all(-1).flatten(1))
            matched.append((chosen == ref).all(-1))
            cheap.append((baseline(g,e,"energy")[0] == ref).all(-1))
    pick, good, success, energy = (torch.cat(v).cpu().numpy() for v in
                                  (choices, truths, matched, cheap))
    available = good.any(1)
    mixed = available & ~good.all(1)
    np.savez_compressed(path, rows=reserved.cpu().numpy(), pick=pick, mixed=mixed,
                        available=available, exact=success, energy=energy)
    values = dict(mixed=mixed, available=available, exact=success, energy=energy,
                  gain=success & ~energy, loss=energy & ~success)
    return dict(panels=int(len(success)), layouts=int(len(reserved)),
                **{name:int(v.sum()) for name,v in values.items()},
                by_step={name:v.reshape(10,-1).sum(1).tolist() for name,v in values.items()},
                digest=digest(path.read_bytes()))


def train(out, seed, kind, data, draws, reserved, meta):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(310000 + seed)
    model = Selector(kind).cuda().to(memory_format=torch.channels_last)
    moving = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, betas=(.9,.95), eps=1e-8,
                            weight_decay=.01, fused=True)
    params = list(model.parameters())
    averages = list(moving.parameters())
    steps = torch.arange(10,device="cuda")
    stem = f"{seed}-{kind}"
    # A same-data energy parity check before the first update.
    with torch.no_grad():
        x, _, g, e = batch(data, steps, draws[0])
        if not torch.equal(choose(model(x,g,e),g)[0],baseline(g,e,"energy")[0]):
            raise RuntimeError("initialization changed answer")
    stats = dict(seed=seed, kind=kind, **meta, **complexity(model), points=[])
    total = torch.zeros(6, device="cuda")
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i, index in enumerate(draws.unbind(),1):
        x, ref, g, e = batch(data, steps, index)
        opt.param_groups[0]["lr"] = lr = learning_rate(i)
        opt.zero_grad(set_to_none=True)
        decision = model(x,g,e)
        loss, terms = exact_loss(decision,g,ref)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(averages,params,.01)
            flags = (g == ref[:,None,None]).all(-1).flatten(1)
            mixed = flags.any(1) & ~flags.all(1)
            total[:3] += terms
            total[3] += loss.detach()
            total[4] += norm
            total[5] += mixed.sum()
        if i % RECORD == 0:
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            bce,pair,mass,obj,grad,informative = total.tolist()
            total.zero_()
            stats["points"].append(dict(step=i, elapsed=round(elapsed,3), lr=lr,
                                         bce=bce/RECORD, pair=pair/RECORD, mass=mass/RECORD,
                                         loss=obj/RECORD, gradient=grad/RECORD,
                                         mixed=int(informative)))
            write(out/(stem+".json"),stats)
            print(stem, i, round(obj/RECORD,5), round(elapsed,2), flush=True)
    stats["train_seconds"] = elapsed
    stats["peak_bytes"] = torch.cuda.max_memory_allocated()
    save = out/(stem+".pt")
    torch.save(dict(seed=seed,kind=kind,updates=UPDATES,code=meta["code"],
                    ema={k:v.cpu() for k,v in moving.state_dict().items()}), save)
    stats["weight_sha256"] = digest(save.read_bytes())
    # Check that the exact exported weights can be loaded on the deployment model.
    check = Selector(kind).cuda().to(memory_format=torch.channels_last).eval()
    check.load_state_dict(torch.load(save,map_location="cpu",weights_only=True)["ema"],strict=True)
    if any(not torch.equal(p,q) or not torch.isfinite(q).all()
           for p,q in zip(moving.parameters(),check.parameters(),strict=True)):
        raise ValueError("bad final checkpoint")
    stats["reserved"] = diagnostic(check,data,reserved,out/(stem+".npz"))
    stats["train_and_diagnostic_seconds"] = time.perf_counter()-start
    write(out/(stem+".json"),stats)
    print("sealed",stem,stats["weight_sha256"],flush=True)
    return stats


def main():
    from selector_data import load_training
    parser = argparse.ArgumentParser()
    for key in ("reader","train","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or not os.getenv("SLURM_JOB_ID"):
        raise RuntimeError("use one allocated GPU")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    start = time.perf_counter()
    summary = dict(job=int(os.environ["SLURM_JOB_ID"]), gpu=torch.cuda.get_device_name(),
                   torch=str(torch.__version__), cuda=torch.version.cuda, numpy=np.__version__,
                   code=digest((args.out/"code.txt").read_bytes()),
                   reader=digest((args.reader/"aggregate.json").read_bytes()), fits=[])
    for seed in SEEDS:
        arrays = load_training(args.reader,args.train,seed)
        data = tuple(torch.as_tensor(a,device="cuda") for a in arrays)
        del arrays
        draws, reserved = plan(seed)
        meta = dict(code=summary["code"],draws=digest(draws.tobytes()),split=digest(reserved.tobytes()))
        order = torch.as_tensor(draws,device="cuda")
        hold = torch.as_tensor(reserved,device="cuda")
        print("verified seed",seed,meta,flush=True)
        for kind in KINDS:
            summary["fits"].append(train(args.out,seed,kind,data,order,hold,meta))
            summary["elapsed"] = time.perf_counter()-start
            write(args.out/"progress.json",summary)
        del data
    write(args.out/"aggregate.json",summary)


if __name__ == "__main__":
    main()
