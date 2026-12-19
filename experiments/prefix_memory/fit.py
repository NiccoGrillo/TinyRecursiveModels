"""Continued whole-network fitting on fresh generated layouts on Isambard-AI."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

from backbone import released, energy, WEIGHTS
from io_utils import digest, start, manifest, sources, save_json, table
from protocol import (ARMS, SEEDS, STEPS, PACK, CHUNK, GAP, GRADED, PEAK, WARM, EMA,
                      LENGTHS, WIDTHS, TRAIN, objective, rate, plan)
from solver import Solver, prime


@torch.no_grad()
def progress(model, dev, ema):
    """Fixed development slice, canonical training loss and reference only."""
    saved = {k: p.detach().clone() for k, p in model.named_parameters()}
    model.load_state_dict(ema, strict=True)
    model.eval()
    torch.cuda.manual_seed(614272)
    x, y = dev
    records = []
    for i in range(0, len(x), 8):
        v, label = x[i:i+8], y[i:i+8]
        state = model.start(v, 8)
        for _ in range(4):
            out = model(v, state)
            state = out.state
        choice = energy(model.base, state.z, model.inputs(v, 8)).view(8,-1).argmin(0)
        exact = out.logp.argmax(-1).eq(label).all(-1)
        nll = -out.logp.gather(-1, label[None, ..., None].expand(8,-1,-1,1)).squeeze(-1).mean(-1)
        index = torch.arange(len(v), device=v.device)
        records.append(torch.stack((nll.mean(0), exact[0].float(), exact.any(0).float(),
                                    exact[choice, index].float()), 1))
    model.load_state_dict(saved, strict=True)
    model.train()
    return dict(zip(("nll", "root", "any", "selected"),
                    torch.cat(records).mean(0).cpu().tolist()))


def fit(data, run, arm, seed, audit_id):
    if arm not in ARMS or seed not in SEEDS or not audit_id.isdecimal():
        raise ValueError("unregistered run")
    start(run, seed)
    audit = json.loads((run.parent/audit_id/"audit.json").read_text())
    code = sources()
    if any(n not in audit["arms"] for n in ARMS):
        raise ValueError("missing preflight")
    for key in ("solver.py", "memory.py", "protocol.py", "backbone.py", "io_utils.py",
                "validation.json", "LOCK.md", "run.slurm"):
        if code[key] != audit["code"][key]:
            raise ValueError(f"{key} changed since preflight")
    model = Solver(released(data), arm).cuda()
    prime(model)
    model.train()
    train_x, train_y = (table(data, "train", key) for key in ("question", "answer"))
    assert len(train_x) == TRAIN
    dev = tuple(table(data, "dev", key)[:256] for key in ("question", "answer"))
    groups = [dict(params=model.base.parameters(), lr=PEAK[0])]
    if arm != "plain":
        groups.append(dict(params=model.memory.parameters(), lr=PEAK[1]))
    opt = torch.optim.AdamW(groups, betas=(.9, .95), weight_decay=.01, fused=True)
    params = list(model.parameters())
    ema = {k: p.detach().clone() for k,p in model.named_parameters()}
    if set(ema) != set(model.state_dict()):
        raise RuntimeError("EMA must include every state entry")
    config = dict(seed=seed, arm=arm, audit=audit_id, steps=STEPS, pack=PACK, widths=WIDTHS,
                  lengths=LENGTHS, chunk=CHUNK, gap=GAP, graded=GRADED, peak_lr=PEAK,
                  warmup=WARM, ema=EMA, parameters=sum(p.numel() for p in params),
                  base=model.base.config.model_dump(), release=WEIGHTS,
                  train=manifest("train")["sha256"], dev=manifest("dev")["sha256"],
                  dev_count=len(dev[0]), code=code)
    save_json(run/"config.json", config)
    print("training", arm, seed, config["parameters"])
    plan_hash = hashlib.sha256()
    begin = time.monotonic()
    meters = []
    # Each bin tracks [problems, exact root, any exact, exact lanes, distinct,
    # distinct given all wrong, all wrong, last-half additions, solved lanes].
    bins = torch.zeros(4,4,9, device="cuda", dtype=torch.long)
    exposure = writes = 0
    history = []
    for s,k,t,ids in plan(seed):
        plan_hash.update(bytes((k,t))+ids.numpy().tobytes())
        torch.cuda.manual_seed(seed*100000+s)
        if t == 1:
            ix = ids.cuda()
            x, y = train_x[ix], train_y[ix]
            state = model.start(x, k)
            exposure += len(ids)
        opt.zero_grad(set_to_none=True)
        for group, peak in zip(opt.param_groups, PEAK):
            group["lr"] = peak*rate(s)
        result = model(x, state)
        state = result.state.detach()
        loss, stats = objective(result, y, arm)
        with torch.no_grad():
            pred = result.logp.argmax(-1)
            exact = pred.eq(y).all(-1)
            # Unique decoded grids within a layout, for training diagnostics only.
            distinct = torch.ones_like(exact)
            for i in range(1, k):
                distinct[i] = ~pred[i:i+1].eq(pred[:i]).all(-1).any(0)
            any_hit = exact.any(0)
            bins[k.bit_length()-1,t-1] += torch.stack((
                torch.ones_like(any_hit).sum(), exact[0].sum(), any_hit.sum(), exact.sum(),
                distinct.sum(), (distinct & ~any_hit).sum(), (~any_hit).sum(),
                (any_hit & ~exact[:max(1,k//2)].any(0)).sum(), (distinct & exact).sum()))
            if result.writes:
                gates = result.writes[-1][1].detach().mean()
                size = result.writes[-1][-1]
                writes += PACK*(CHUNK//GAP-int(t==1))
            else:
                gates = size = stats.new_zeros(())
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.values()), params, 1.-EMA)
        meters.append(torch.cat((stats,torch.stack([grad, gates, size]))))
        del result, loss
        if s in (1, 10) or s%100 == 0:
            names = ("loss", "nll", "portfolio", "ramp", "convergence", "forecast",
                     "exact", "any", "grad", "gate", "write_rms")
            row = dict(step=s, updates=len(meters), **dict(zip(names, torch.stack(meters).mean(0).tolist())),
                       layouts=exposure, descents=s*PACK*CHUNK, sync_rows=writes,
                       peak_bytes=torch.cuda.max_memory_allocated(), strata=bins.tolist())
            bins.zero_()
            if s%3000 == 0:
                row["dev"] = progress(model, dev, ema)
                history.append((s, row["dev"]))
            row["seconds"] = round(time.monotonic()-begin, 3)
            with (run/"train.jsonl").open("a") as out:
                print(json.dumps(row, allow_nan=False), file=out)
            print(json.dumps({a:b for a,b in row.items() if a!="strata"}, allow_nan=False))
            meters.clear()
        if s%1000 == 0:
            payload = dict(step=s, config=config, arm=arm, seed=seed, ema=ema,
                           schedule_sha=plan_hash.hexdigest(), layouts=exposure, sync_rows=writes)
            path = run/f"ema_{s}.pt"
            torch.save(payload, run/"saving.tmp")
            (run/"saving.tmp").replace(path)
    done = dict(arm=arm, seed=seed, steps=STEPS, seconds=time.monotonic()-begin,
                descents=STEPS*PACK*CHUNK, layouts=exposure, sync_rows=writes,
                schedule_sha=plan_hash.hexdigest(), ema_sha=digest(path), development=history)
    save_json(run/"done.json", done)
    print("complete", done)


if __name__ == "__main__":
    data, run, arm, seed, audit_id = sys.argv[1:]
    fit(Path(data), Path(run), arm, int(seed), audit_id)
