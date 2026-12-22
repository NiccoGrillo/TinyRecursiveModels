"""One clock-blind local reader for four terminal budgets on the original train split.

Run once per seed in q1 plus selector_data.py, train_selector.py and this file.
Only 21-step grids are new. The other three endpoints use authenticated A3
training predictions. The 200 reserved layouts are a final diagnostic only.
"""
import argparse
import copy
import os
from pathlib import Path
import time

import numpy as np
import torch

if __package__:
    from . import contrast, selection, selector_data, solver, train_selector as recipe
    from ..answer_archive import budget
    from ..live_budget import adaptive as a
else:
    import adaptive as a
    import budget
    import contrast
    import selection
    import selector_data
    import solver
    import train_selector as recipe


require = solver.require
BUDGETS = ((16, 21), (8, 42), (4, 84), (4, 168))
NAMES = tuple(f"{k}x{t}" for k,t in BUDGETS)
HERE = Path(__file__).resolve().parent


def training_draw(seed, batch):
    return 46000000 + 100000 * seed + 100 * batch


@torch.no_grad()
def early(ops, base, tokens, draw):
    """Preserve native eight-wide initialization, noise shape and decoding order."""
    state = a.begin(ops, base, tokens, draw, 8)
    a.reset(tokens.device, draw + 1)
    for _ in range(21):
        state.z = ops.step(base, state.z, state.x, a.noise(state, state.z, 2, None))
    return a.observe(ops, base, state)


@torch.no_grad()
def collect(ops, base, tokens, seed, first_grids, first_energy):
    """Replay the first archived batch, then collect two eight-start prefixes."""
    require(not base.training and not any(p.requires_grad for p in base.parameters())
            and tokens.ndim == 2 and len(tokens) >= a.BATCH, "need frozen EBR and full first batch")
    probe = a.prefix(ops, base, tokens[:a.BATCH], training_draw(seed, 0), 8)[1]
    require(torch.equal(probe.y, first_grids) and torch.equal(probe.e, first_energy),
            "first A3 42-step batch does not replay")
    grids, energies = [], []
    for b,x in enumerate(tokens.split(a.BATCH)):
        n = len(x)
        if n < a.BATCH:
            x = torch.cat((x, x[:1].expand(a.BATCH-n,-1)))
        draw = training_draw(seed, b)
        left = early(ops, base, x, draw)
        right = early(ops, base, x, draw+10)
        pair = left.append(right)
        grids.append(pair.y[:n])
        energies.append(pair.e[:n])
    g, e = torch.cat(grids), torch.cat(energies)
    require(g.shape == (len(tokens),16,tokens.size(1)) and g.dtype == torch.uint8 and g.max() <= 5
            and e.shape == g.shape[:2] and e.dtype == torch.float32 and torch.isfinite(e).all(),
            "invalid 21-step panel")
    return g, e


def endpoints(fresh, archived):
    """An endpoint has exactly one grid per attempt, no earlier nominations."""
    y,e = archived
    g,energy = fresh
    require(y.ndim == 5 and y.shape[2:4] == (8,3) and y.shape[:-1] == e.shape
            and g.shape == (*y.shape[:2],16,y.size(-1)) and energy.shape == g.shape[:-1],
            "misaligned terminal banks")
    return (fresh,) + tuple((y[:,:,:k,i], e[:,:,:k,i]) for i,(k,_) in enumerate(BUDGETS[1:]))


def blind(seed):
    torch.manual_seed(310000 + seed)
    model = selection.Selector("local")
    # clock is nonpersistent, so the evaluator must explicitly repeat this reset.
    model.reader.clock.zero_()
    return model


def read(model, x, grids, energy):
    # The helper's 42 argument selects one visible endpoint. Its time features
    # are all zero, even when the real endpoint was 21, 84 or 168.
    return budget.visible(model.reader, x, grids, energy, grids.size(1), 42)


def losses(model, x, reference, panels):
    """Each budget has its own duplicate representatives, valid set and normalizers."""
    terms, mixed = [], []
    for y,e in panels:
        d = read(model, x, y, e)
        good = (y == reference[:,None]).all(-1)
        terms.append(selection.objective(d, good)[0])
        mixed.append((good.any(1) & ~good.all(1)).sum())
    values = torch.stack(terms)
    return values.mean(), torch.cat((values.detach(), torch.stack(mixed).float()))


def batch(panels, checkpoint, index):
    return tuple((g[checkpoint,index], e[checkpoint,index]) for g,e in panels)


@torch.no_grad()
def diagnostic(model, x, ref, panels, held):
    """Final-only inspection. Reader-reserved layouts were seen by the solver."""
    out = {}
    for name,(g,e) in zip(NAMES,panels,strict=True):
        records = []
        for i in range(len(g)):
            for idx in held.split(10):
                y, energy = g[i,idx], e[i,idx]
                scores = read(model, x[idx], y, energy)
                good = (y == ref[idx,None]).all(-1)
                exact = good.gather(1, scores.choose()[:,None]).squeeze(1)
                baseline = good.gather(1, energy.argmin(1,keepdim=True)).squeeze(1)
                records.append(torch.stack((good.any(1), good.any(1) & ~good.all(1),
                                            exact, baseline, torch.isfinite(scores.score).all(1)),1))
        values = torch.cat(records).reshape(len(g),len(held),5)
        require(values[:,:,4].all(), "nonfinite diagnostic scores")
        counts = values.sum(1).cpu().numpy()
        keys = ("available","mixed","exact","energy")
        out[name] = dict(layouts=len(held), panels=len(g)*len(held),
                         by_checkpoint={k:counts[:,j].tolist() for j,k in enumerate(keys)},
                         **{k:int(counts[:,j].sum()) for j,k in enumerate(keys)})
    return out


def progress(out, stage, step, total, start, **extra):
    elapsed = time.monotonic()-start
    eta = elapsed*(total-step)/(60*step) if step else None
    status = dict(stage=stage, step=step, total=total, seconds=elapsed,
                  eta_minutes=eta, eta_scope="current stage", **extra)
    solver.write(out/"progress.json", status)
    print(stage, step, "/", total, "elapsed seconds", round(elapsed,1), flush=True)


def fit_reader(args, x, reference, panels, code):
    draws, hold = recipe.plan(args.seed)
    order = torch.as_tensor(draws,device=x.device)
    reserved = torch.as_tensor(hold,device=x.device)
    checkpoints = torch.arange(len(contrast.STEPS),device=x.device)
    torch.cuda.reset_peak_memory_stats()
    net = blind(args.seed).cuda().to(memory_format=torch.channels_last)
    moving = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(),lr=.001,betas=(.9,.95),eps=1e-8,weight_decay=.01,fused=True)
    params, averages = list(net.parameters()), list(moving.parameters())
    with torch.no_grad():
        for g,e in batch(panels,checkpoints,order[0]):
            d = read(net,x[order[0]],g,e)
            require(torch.equal(d.choose(),e.argmin(1)), "energy initialization mismatch")
    stats = dict(draws=recipe.digest(draws.tobytes()), split=recipe.digest(hold.tobytes()),
                 parameters=sum(p.numel() for p in params), points=[])
    total = torch.zeros(9,device=x.device)
    torch.cuda.synchronize()
    start = time.monotonic()
    progress(args.out,"train",0,recipe.UPDATES,start)
    for step,idx in enumerate(order.unbind(),1):
        opt.param_groups[0]["lr"] = lr = recipe.learning_rate(step)
        opt.zero_grad(set_to_none=True)
        loss, metrics = losses(net,x[idx],reference[idx],batch(panels,checkpoints,idx))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(averages,params,.01)
            total[:8] += metrics
            total[8] += norm
        if step % recipe.RECORD == 0:
            torch.cuda.synchronize()
            summary = total.cpu().tolist()
            total.zero_()
            stats["points"].append(dict(step=step, lr=lr, elapsed=time.monotonic()-start,
                loss=sum(summary[:4])/(4*recipe.RECORD),
                endpoint_loss={name:summary[i]/recipe.RECORD for i,name in enumerate(NAMES)},
                mixed={name:int(summary[i+4]) for i,name in enumerate(NAMES)},
                gradient=summary[8]/recipe.RECORD))
            progress(args.out,"train",step,recipe.UPDATES,start,**stats)
    torch.cuda.synchronize()
    stats.update(train_seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated())
    require(not moving.reader.clock.any() and all(torch.isfinite(p).all() for p in averages),
            "clock or EMA corruption")
    final = args.out/"final.pt"
    payload = dict(reader={k:v.cpu() for k,v in moving.reader.state_dict().items()},
                   seed=args.seed, step=recipe.UPDATES, clock="blind", code=code)
    torch.save(payload,final)
    saved = torch.load(final,map_location="cpu",weights_only=True)
    check = blind(args.seed).cuda().to(memory_format=torch.channels_last).eval()
    check.reader.load_state_dict(saved["reader"],strict=True)
    require(all(torch.equal(p,q) for p,q in zip(check.parameters(),averages,strict=True))
            and not check.reader.clock.any(), "export did not replay")
    stats["reserved"] = diagnostic(check,x,reference,panels,reserved)
    return stats


def generate(args, ops, arrays, paths):
    from dataset.common import read_metadata
    metadata = read_metadata(str(arrays),"train")
    # The loader hashes both the archive and each panel before deserialization.
    arr = selector_data.load_training(args.reader,arrays/"train",args.seed)
    x, ref, y, e = (torch.as_tensor(z,device="cuda") for z in arr)
    del arr
    tokens = x.long()
    fresh, records = [], []
    start = time.monotonic()
    progress(args.out,"collect",0,len(paths),start)
    for i,(step,triple) in enumerate(paths.items()):
        before = time.monotonic()
        base = contrast._ema(solver,triple,step,metadata,torch.device("cuda"))
        g,energy = collect(ops,base,tokens,args.seed,y[i,:a.BATCH,:,0],e[i,:a.BATCH,:,0])
        del base
        fresh.append((g,energy))
        digest = recipe.digest(g.cpu().numpy().tobytes()+energy.cpu().numpy().tobytes())
        records.append(dict(step=step,checkpoint=triple[1],replayed_42=True,sha256=digest,
                            seconds=time.monotonic()-before))
        progress(args.out,"collect",i+1,len(paths),start,records=records)
    panels = endpoints(tuple(torch.stack(v) for v in zip(*fresh)),(y,e))
    return x,ref,panels,records


def main(args):
    started = time.monotonic()
    job = os.environ.get("SLURM_JOB_ID","")
    require(job.isdigit() and args.fit.name==selector_data.SOLVER_JOBS[args.seed]
            and args.reader.name=="9774300" and not (args.out/"final.pt").exists()
            and not (args.out/"done.json").exists(), "unexpected training parents or output")
    os.environ["EBR_FUSED_ATTN_IMPL"] = "triton"
    info = solver.gpu_setup(args.out)
    torch.set_float32_matmul_precision("high")
    import backbone
    import pretrain
    from evaluators import common
    solver.source(Path(pretrain.__file__).resolve().parent)
    require(solver.sha(common.__file__)=="65dbd6090d720ab6713135513e644fccaac3d8a6ca900cbe44e3ad3721044835"
            and all(solver.sha(HERE/k)==v for k,v in contrast.HELPERS.items())
            and a.BATCH==16 and tuple(selector_data.STEPS)==contrast.STEPS, "wrong panel helpers")
    # Authenticate the A1 status digest through the immutable A3 job receipts.
    _,report = selector_data._report(args.reader,args.seed)
    status, = report["status"]
    arrays,paths = contrast._jobs(solver,args.seed,[(args.fit,status)])
    require(report["checkpoint_digests"] == {str(n):triple[1] for n,triple in paths.items()},
            "checkpoint set differs from A3")
    code = solver.sha(args.out/"code.txt")
    x,reference,panels,records = generate(args,backbone,arrays,paths)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    with torch.autocast("cuda",enabled=False):
        stats = fit_reader(args,x,reference,panels,code)
    executed = len(contrast.STEPS) * ((1000 + (-1000)%a.BATCH)*336 + a.BATCH*8*42)
    done = dict(job=job, step=recipe.UPDATES, seed=args.seed, code=code, clock="blind",
                sha256=solver.sha(args.out/"final.pt"), training_only=True, status=status,
                solver_job=args.fit.name, reader_job=args.reader.name, reader_sha=selector_data.AGGREGATE_SHA,
                budgets=BUDGETS, draws_21="46000000 + 100000*seed + 100*batch + (0 or 10)",
                replayed_42_batches=len(records), executed_solver_steps=executed, collection=records,
                environment=dict(**info,torch=str(torch.__version__),numpy=np.__version__),
                seconds=time.monotonic()-started, **stats)
    solver.write(args.out/"done.json",done)
    progress(args.out,"complete",recipe.UPDATES,recipe.UPDATES,started)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True,choices=contrast.SEEDS)
    for key in ("fit","reader","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    main(parser.parse_args())
