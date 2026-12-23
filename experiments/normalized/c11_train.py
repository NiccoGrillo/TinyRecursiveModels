"""Cross-fit C11 on omitted training layouts. No deployment task labels.

Every training case has four ordinary donor runs P and four fresh noise
streams. Replay those streams unchanged N and under the learned field A.
Only A receives gradients. No optimizer state is shared across conditions.
"""
import argparse
import hashlib
import math
import os
from pathlib import Path
import time

import torch

if __package__:
    from . import c11_model as model, c11_loss as credit, roles_train as folds, solver
else:
    import c11_model as model, c11_loss as credit, roles_train as folds, solver


require, sha, write, read = solver.require, solver.sha, solver.write, folds.read
HERE = Path(__file__).parent
TEACHERS = {
    "9834158": "cc21c59448e441d6057df0cebb353522b10736a75f46c35a71ebc9c28b211a0b",
    "9834255": "2691f19f3a75ad3af50ef731c0581c460c55ce335f24527c8f12e9cb69205155",
    "9834261": "8e4556c69ed89b18ab82a3872fa2d4e3e2ca15b5b57d2d3ee5ec1a250de15ff2",
    "9834265": "71db5f660252482178b9453cb5b6742caf546e033edf55598c112d5e3862b979",
}
STEPS, BATCH, INIT, SHUFFLE = 8000, 12, 110017, 110053
SAVE = 400
PARAMS = 105888


def identity(arm, code):
    require(arm in model.ARMS, "unregistered C11 condition")
    return dict(arm=arm, steps=STEPS, batch=BATCH, init_seed=INIT, shuffle=SHUFFLE,
                train=solver.TRAIN_SHA, code=code, teachers=TEACHERS, params=PARAMS,
                depth=model.STEPS, stop=model.STOP, grad_steps=model.WINDOW, cap=model.CAP)


def plan():
    """Each fold contributes exactly 96 complete passes, without replacement."""
    g = torch.Generator().manual_seed(SHUFFLE)
    # A single random permutation per epoch. Move repeats from a batch
    # crossing an epoch boundary to the end of the new epoch.
    queues = [[] for _ in TEACHERS]
    for step in range(1, STEPS+1):
        k = (step-1) % 4
        if len(queues[k]) < BATCH:
            rest = queues[k]
            nxt = torch.randperm(250, generator=g).tolist()
            queues[k] = rest + [i for i in nxt if i not in rest] + [i for i in nxt if i in rest]
        ids, queues[k] = queues[k][:BATCH], queues[k][BATCH:]
        yield step, k, torch.tensor(ids), 711000000 + 10*step


def rate(step):
    phase = max(0, step-400)/(STEPS-400)
    return 3e-4 * min(step/400, 1.) * (.55 + .45*math.cos(math.pi*phase))


def reset(device, draw):
    if device.type == "cuda":
        torch.cuda.manual_seed(draw)
    else:
        torch.random.default_generator.manual_seed(draw)


def unroll(ops, base, x, perturbed, draw, trace=None):
    """Four time-aligned trajectories, 30 grouped and 12 split descents.

    x and perturbed are [4 * B, L, H] in query-major order. Both halves
    use their own perturbed embeddings. All random draws are explicit.
    """
    require(x.shape == perturbed.shape and len(x) % 4 == 0, "C11 pack mismatch")
    graded = torch.is_grad_enabled() and perturbed.requires_grad
    reset(x.device, draw)
    z = ops.fresh(base, x)
    reset(x.device, draw+1)

    def advance(z, inputs, eps, t):
        with torch.no_grad():
            native = ops.step(base, z.detach(), inputs.detach(), eps)
        if graded and t > model.STEPS-model.WINDOW:
            local = ops.step(base, z, inputs, eps)
            require(local.requires_grad, "missing local energy gradient")
            # Force the exact no-grad solver forward values at every step.
            return native + (local - local.detach())
        return native

    for t in range(1,31):
        z = advance(z, perturbed, .4*torch.randn_like(z), t)
        if trace is not None and t == 1:
            trace[t] = z.detach()
    left, right = z.chunk(2)
    for t in range(31,model.STEPS+1):
        a,b = (perturbed if t <= model.STOP else x).chunk(2)
        u,v = .4*torch.randn_like(left), .4*torch.randn_like(right)
        left = advance(left, a, u, t)
        right = advance(right, b, v, t)
        if trace is not None and t == model.STOP:
            trace[t] = torch.cat((left.detach(),right.detach()))
    logits = base.decode(torch.cat((left,right)))
    return logits.unflatten(0,(4,-1)).transpose(0,1)


@torch.no_grad()
def paired(ops, base, tokens, draw, trace=None):
    x = base.input_embeddings(tokens).repeat(4,1,1)
    donors = unroll(ops, base, x, x, draw).argmax(-1)
    native = unroll(ops, base, x, x, draw+2, trace)
    return x, donors, native


def propose(gen, tokens, donors, directions, x):
    coefficients, shares = gen(tokens, donors)
    delta = model.project(coefficients, directions).transpose(0,1).flatten(0,1)
    return model.adjust(x, delta), delta, shares


def preflight(ops, teacher, gen):
    base, directions, tokens, labels = teacher
    _,_,idx,draw = next(plan())
    tokens, labels = tokens[idx], labels[idx]
    before, after = {}, {}
    x, donors, native = paired(ops, base, tokens, draw, before)
    field, delta, _ = propose(gen, tokens, donors, directions, x)
    delta.retain_grad()
    with torch.no_grad():
        zero = unroll(ops, base, x, model.adjust(x, delta*0), draw+2)
        require(torch.equal(zero,native), "failed zero-change replay")
        expected = unroll(ops, base, x, field.detach(), draw+2, after)
        changed = (field.float()-x.float()).square().mean().sqrt().item()
        shifts = {str(t):float((after[t].float()-before[t].float()).square().mean().sqrt())
                  for t in (1,model.STOP)}
        require(0 < changed < model.CAP+.02 and min(shifts.values()) > 0, "inactive field")
    logits = unroll(ops, base, x, field, draw+2)
    require(torch.equal(expected,logits), "surrogate changed forward values")
    loss,_ = credit.objective(credit.log_probs(logits), labels, donors,
                              credit.log_probs(native), gen.team, 0.)
    loss.backward()
    require(delta.grad is not None and all(p.grad is None for p in base.parameters()),
            "teacher isolation")
    grad = float(delta.grad.float().square().mean().sqrt())
    norm = float(torch.nn.utils.clip_grad_norm_(gen.parameters(),1.,error_if_nonfinite=True))
    require(0 < grad < math.inf and 0 < norm < math.inf, "missing generator gradients")
    gen.zero_grad(set_to_none=True)
    return dict(forward_parity=True,zero_parity=True,frozen=True,rms=changed,shifts=shifts,
                field_grad=grad,gen_grad=norm,initial=folds.digest(gen))


@torch.no_grad()
def account(labels, donors, native, altered, shares, x, field):
    y = labels[:,None]
    miss = ~(donors==y).all(-1).any(1)
    original, edited = native.argmax(-1), altered.argmax(-1)
    hits, new = (original==y).all(-1), (edited==y).all(-1)
    base, alt = hits.any(1), new.any(1)
    sole = miss & (hits.sum(1)==1)
    counts = dict(misses=miss.sum(), native_rescues=(miss & base).sum(),
                  rescues=(miss & alt).sum(), gains=(miss & alt & ~base).sum(),
                  losses=(miss & base & ~alt).sum(), sole=sole.sum(),
                  sole_lost=(sole & ~alt).sum(), hard=(miss & ~base).sum(),
                  native_hits=hits.sum(), hits=new.sum(),
                  changed=(edited!=original).any(-1).sum())
    shift = field.float()-x.float()
    diag = dict(rms=shift.square().mean().sqrt(), unchanged=(shift==0).all(-1).float().mean(),
                active=shares.square().sum(1).reciprocal().mean(),
                peak_share=shares.amax(1).mean(),
                between=shift.unflatten(0,(4,-1)).std(0,unbiased=False).square().mean().sqrt())
    return miss, counts, diag


def fit_step(ops, teacher, gen, idx, draw, step):
    base, directions, tokens, labels = teacher
    tokens, labels = tokens[idx], labels[idx]
    x, donors, native = paired(ops, base, tokens, draw)
    field,_,shares = propose(gen, tokens, donors, directions, x)
    altered = unroll(ops, base, x, field, draw+2)
    loss, stats = credit.objective(credit.log_probs(altered), labels, donors,
                                   credit.log_probs(native), gen.team, (step-1)/(STEPS-1))
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(gen.parameters(),1.,error_if_nonfinite=True)
    miss, counts, diag = account(labels, donors, native, altered, shares, x, field)
    return miss, counts, dict(**stats, **diag, grad_norm=norm)


def train(root, out, arm, deadline, prior=None):
    import backbone, pretrain
    job = os.environ.get("SLURM_JOB_ID", "")
    require(job == out.name and job.isdecimal() and not (out/"config.json").exists(),
            "need fresh C11 allocation")
    started = time.monotonic()
    info = solver.gpu_setup(out)
    torch.set_float32_matmul_precision("high")
    solver.source(Path(pretrain.__file__).resolve().parent)
    require(not (root/"data/test.csv").exists() and not (root/"data/test").exists(),
            "training data only")
    raw = solver.prepare(root/"data/train.csv", out/"source_arrays")
    teachers, records = [], []
    for (parent,digest),seed in zip(TEACHERS.items(),folds.folds.SEEDS,strict=True):
        folder = root/"jobs"/parent
        require(sha(folder/"solver.pth")==digest, "wrong held-out teacher")
        (base,_,x,y), source = folds.teacher(folder,seed,raw,HERE/"fold_driver.py")
        require(not any(p.requires_grad for p in base.parameters()), "unfrozen teacher")
        teachers.append((base,model.basis(base),x,y))
        records.append(source)
    del raw
    torch.manual_seed(INIT)
    net = model.Generator(arm).cuda()
    require(sum(p.numel() for p in net.parameters())==PARAMS, "unexpected generator size")
    config = dict(identity=identity(arm,sha(out/"code.txt")),initial=folds.digest(net),
                  teachers=records, training_only=True)
    write(out/"config.json",config)
    print("C11",arm,"verified four teachers",flush=True)
    checks = preflight(backbone, teachers[0], net)
    write(out/"audit.json",dict(**checks,**info,torch=str(torch.__version__)))
    print("C11 preflight",checks,flush=True)
    ema = {k:v.detach().clone() for k,v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(),lr=rate(1),betas=(.9,.95),weight_decay=.01)
    trace, steps, seconds = [], 0, 0.
    seen = torch.zeros((4,250),dtype=torch.bool,device="cuda")
    if prior is not None:
        saved = read(prior/"saved.json")
        require(sha(prior/"resume.pt")==saved["sha256"],"bad resume digest")
        state = torch.load(prior/"resume.pt",weights_only=True,map_location="cpu")
        require(config==state["config"] and 0<saved["step"]==state["step"]<STEPS,
                "incompatible restart")
        net.load_state_dict(state["model"],strict=True)
        opt.load_state_dict(state["optimizer"])
        ema = {k:v.cuda() for k,v in state["ema"].items()}
        trace,steps,seconds = state["trace"],state["step"],state["seconds"]
        seen.copy_(state["seen"])
        del state
    start = time.monotonic()
    sums, visits, window = None, None, 0
    schedule = hashlib.sha256()
    for t,k,ids,draw in plan():
        schedule.update(ids.numpy().astype("<i8").tobytes())
        schedule.update(f"{t}-{k}-{draw}".encode())
        if t <= steps:
            continue
        idx = ids.to("cuda")
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = rate(t)
        miss, counts, diag = fit_step(backbone, teachers[k], net, idx, draw, t)
        opt.step()
        with torch.no_grad():
            for n,p in net.state_dict().items():
                ema[n].lerp_(p,.005)
            seen[k,idx] |= miss
            values = torch.stack([*counts.values(),*diag.values()]).double()
            sums = values if sums is None else sums + values
            if visits is None:
                visits = torch.zeros((4,4),device="cuda",dtype=torch.int64)
            visits[k] += torch.stack([counts[n] for n in ("misses","hard","gains","losses")])
        window += 1
        guard = time.time() > deadline
        if t in (1,5,20,50) or t%100==0 or guard:
            totals = sums.tolist()
            values = dict(zip(counts,map(int,totals[:len(counts)]),strict=True))
            values.update(zip(diag,(v/window for v in totals[len(counts):]),strict=True))
            require(all(math.isfinite(v) for v in values.values()) and values["grad_norm"]>0
                    and values["gains"]-values["losses"]==values["rescues"]-values["native_rescues"]
                    and 0<values["rms"]<model.CAP+.02, "invalid telemetry")
            elapsed = seconds + time.monotonic()-start
            item = dict(step=t,total=STEPS,updates=window,rows=window*BATCH,fit_seconds=elapsed,
                        stage="train",lr=rate(t),eta_minutes=(STEPS-t)*elapsed/(60*t),
                        peak_bytes=torch.cuda.max_memory_allocated(),by_fold=visits.tolist(),
                        distinct_missed=seen.sum(1).tolist(),**values)
            trace.append(item)
            write(out/"trace.json",trace)
            write(out/"progress.json",item)
            print("C11",arm,t,item,flush=True)
            window, sums, visits = 0, None, None
        if t%SAVE==0 or guard:
            state = dict(config=config,step=t,trace=trace,seconds=elapsed,ema=ema,seen=seen,
                         model=net.state_dict(),optimizer=opt.state_dict())
            h = folds.store(out,"resume.pt",state,sha)
            write(out/"saved.json",dict(step=t,sha256=h))
            if guard and t<STEPS:
                raise SystemExit(75)
    for (base,_,_,_), record in zip(teachers,records,strict=True):
        require(folds.digest(base)==record["raw"] and all(p.grad is None for p in base.parameters()),
                "teacher state changed")
    require(sum(v["updates"] for v in trace)==STEPS and all(torch.isfinite(p).all() for p in ema.values()),
            "incomplete run or invalid weights")
    net.load_state_dict(ema,strict=True)
    learned = folds.digest(net)
    require(learned!=config["initial"],"no learned change")
    final = folds.store(out,"final.pt",dict(ema=ema,step=STEPS,identity=config["identity"]),sha)
    write(out/"done.json",dict(job=job,step=STEPS,arm=arm,ema=learned,weights=final,
          config=sha(out/"config.json"),audit=sha(out/"audit.json"),trace=sha(out/"trace.json"),
          schedule=schedule.hexdigest(),seconds=elapsed,elapsed=time.monotonic()-started,
          prior=prior.name if prior else None))
    print("C11 verified through update",STEPS,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--arm",choices=model.ARMS,required=True)
    cli.add_argument("--deadline",type=int,required=True)
    cli.add_argument("--prior",type=Path)
    train(**vars(cli.parse_args()))
