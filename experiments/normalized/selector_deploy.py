"""A3 prediction and deployment cost. No file, label or route-scoring inputs.

The full reader is timed from device input to selected device grid. All five
scorers are also timed separately on each shared GPU bank. Additive estimates
combine the common generation time with those cached scoring times.
"""
import time

import numpy as np
import torch

if __package__:
    from .contrast import BATCH, CLOCKS, ROWS, SEEDS, STARTS
    from .selection import KINDS, baseline, choose
else:
    from contrast import BATCH, CLOCKS, ROWS, SEEDS, STARTS
    from selection import KINDS, baseline, choose


METHODS = (*KINDS, "energy", "vote")
DRAW = "86000000 + 100000*fit_seed + 100*batch"


def _panels(base, tokens, draw, adaptive, backbone):
    """Same tail padding and packing as contrast._collect, retaining GPU tensors."""
    if len(tokens) < BATCH:
        tokens = torch.cat((tokens,tokens[:1].expand(BATCH-len(tokens),-1)))
    state, bank = adaptive.prefix(backbone,base,tokens,draw,STARTS)
    bank = adaptive.finish(backbone,base,state,bank,last=CLOCKS[-1])

    def unpack(a):
        return a.unflatten(1,(len(CLOCKS),STARTS)).transpose(1,2)
    return tokens, unpack(bank.y), unpack(bank.e)


def _select(method, models, x, grids, energy):
    scores = None
    if method in KINDS:
        decision = models[method](x,grids,energy)
        answer, start, clock = choose(decision,grids)
        scores = decision.score
    else:
        answer, start, clock = baseline(grids,energy,method)
    return answer, (clock*STARTS+start).byte(), scores


def _start():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    return time.perf_counter(), resident


def _elapsed(begin):
    torch.cuda.synchronize()
    seconds = time.perf_counter()-begin[0]
    peak = torch.cuda.max_memory_allocated()
    return dict(seconds=seconds, peak_bytes=peak, extra_bytes=peak-begin[1],
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def _total(records):
    seconds = sum(r["seconds"] for r in records)
    memory = {k:max(r[k] for r in records) for k in ("peak_bytes","extra_bytes","peak_reserved_bytes")}
    return dict(seconds=seconds,ms=1000*seconds/ROWS,batches=len(records),**memory)


def _batch(base, tokens, seed, models, adaptive, backbone, b):
    draw = 86000000 + 100000*seed + 100*b
    begin = _start()
    x,g,e = _panels(base,tokens,draw,adaptive,backbone)
    # One synchronized split within the directly measured end-to-end pass.
    generation = _elapsed(begin)
    versions = x._version, g._version, e._version
    answer, winner, full_scores = _select("full",models,x,g,e)
    full = _elapsed(begin)
    if (g.shape != (BATCH,STARTS,len(CLOCKS),x.shape[1]) or g.dtype != torch.uint8
            or e.shape != g.shape[:-1] or e.dtype != torch.float32 or g.max() > 5
            or not torch.isfinite(e).all() or not torch.isfinite(full_scores).all()):
        raise ValueError("invalid deployment bank or scores")
    # Rotate first position among the cached scorers. Do not copy the bank to
    # the host, grade, or call the solver again between arms.
    offset = b % len(METHODS)
    picks, times = {}, {}
    for arm in METHODS[offset:]+METHODS[:offset]:
        begin = _start()
        selected, pick, scores = _select(arm,models,x,g,e)
        times[arm] = _elapsed(begin)
        if versions != (x._version,g._version,e._version):
            raise ValueError("selector changed shared inputs")
        if scores is not None and not torch.isfinite(scores).all():
            raise ValueError("nonfinite selector score")
        if arm == "full" and (not torch.equal(selected,answer) or not torch.equal(pick,winner)):
            raise ValueError("cached and end-to-end full choices disagree")
        picks[arm] = pick
    return (g,e,torch.stack([picks[m] for m in METHODS],1)), (generation,full,times)


@torch.no_grad()
def _deploy(base, tokens, seed, models, adaptive, backbone):
    # Warm all kernels with the first real shape and replay exactly that draw.
    # This extra batch never contributes to the denominators or timed passes.
    start = time.perf_counter()
    probe,_ = _batch(base,tokens[:BATCH],seed,models,adaptive,backbone,0)
    torch.cuda.synchronize()
    warmup_seconds = time.perf_counter()-start
    rows = []
    costs = []
    for b,x in enumerate(tokens.split(BATCH)):
        bank,cost = _batch(base,x,seed,models,adaptive,backbone,b)
        if b == 0:
            if any(not torch.equal(p,v) for p,v in zip(probe,bank)):
                raise ValueError("first-batch grids, energies or choices failed exact replay")
            del probe
        # Host transfer and audit storage are outside all deployment timers.
        rows.append(tuple(v[:len(x)].cpu().numpy() for v in bank))
        costs.append(cost)
        del bank
    arrays = {key:np.concatenate(values) for key,values in
              zip(("grids","energy","choices"),zip(*rows))}
    generation = _total([c[0] for c in costs])
    direct = _total([c[1] for c in costs])
    scoring = {m:_total([c[2][m] for c in costs]) for m in METHODS}
    work = STARTS*CLOCKS[-1]
    timings = dict(seed=seed,methods=list(METHODS),batch=BATCH,rows=ROWS,padded_rows=(-ROWS)%BATCH,
        starts=STARTS,clocks=list(CLOCKS),depth=CLOCKS[-1],total_steps=work,candidates=STARTS*len(CLOCKS),
        executed_steps=len(costs)*BATCH*work,draws=DRAW,probe_exact=True,full_replay_exact=True,
        warmup_batches=1,warmup_steps=BATCH*work,warmup_seconds=warmup_seconds,
        generation=generation,full_end_to_end=direct,scoring=scoring,
        additive_ms={m:generation["ms"]+scoring[m]["ms"] for m in METHODS},
        timing="Synchronized device input to selected device grid. Full measured directly with one "
               "synchronized generation split. Additive estimates sum generation and cached scoring. "
               "Milliseconds per real layout include padded work. Warmup and host copies excluded.",
        memory="Maximum per-batch allocated and reserved bytes with solver and all readers resident. "
               "Extra bytes above each measurement's entry allocation.",
        choice_index="8*clock_index + start in methods order")
    return arrays,timings


def run(base, tokens, seed, models, adaptive, backbone):
    """Evaluate one fixed solver fit and its three fitted readers on input cells only."""
    if (seed not in SEEDS or adaptive.BATCH != BATCH or base.training
            or any(p.requires_grad for p in base.parameters()) or torch.is_inference_mode_enabled()):
        raise ValueError("use a frozen A1 solver, registered seed and ordinary no-grad mode")
    if (tokens.shape != (ROWS,900) or tokens.dtype != torch.int32 or not tokens.is_cuda
            or tokens.min() < 1 or tokens.max() > 4):
        raise ValueError("expected 1000 public questions as CUDA int32 inputs")
    if (set(models) != set(KINDS) or any(m.training or m.kind != k or not m.use_energy
            for k,m in models.items())):
        raise ValueError("expected full, local and scalar evaluation models")
    # EBR uses its own bfloat16 solver path. Selectors match FP32 training.
    with torch.autocast("cuda",enabled=False):
        return _deploy(base,tokens,seed,models,adaptive,backbone)
