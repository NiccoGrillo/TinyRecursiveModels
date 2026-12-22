"""Synchronized terminal-only measurements for the original Maze-Hard sweep.

Only input tokens and sealed candidates/choices enter this module. The
canonical path runs consecutive four-start groups. A native pack is a
separate implementation and its resulting decisions are audited separately.
"""
import math
import time

import numpy as np
import torch

if __package__:
    from . import width_roll
    from ..answer_archive import budget
else:
    import width_roll
    import budget


BATCH = width_roll.a.BATCH
ROWS = 1000
SAMPLE = (*range(8), 62)
SINGLE = ((4, 84), (8, 42), (16, 21),
          (8, 84), (16, 42), (32, 21),
          (8, 168), (16, 84), (32, 42))
MIXED = ((16, 21), (8, 42), (16, 42), (32, 42))


def paths():
    """key, depth, four-lane solver indices, native packing flag."""
    plain = [(f"w{w}d{d}", d, (0,)*(w//4), False) for w,d in SINGLE]
    mixed = [(f"mix_w{w}d{d}", d, (0,)*(w//8)+(1,)*(w//8), False) for w,d in MIXED]
    native = [(k, d, blocks, True) for k,d,blocks,_ in plain if len(blocks) in (2,4)]
    return plain + mixed + native


def _batch(tokens, index):
    x = tokens[index*BATCH:(index+1)*BATCH]
    n = len(x)
    return (x if n == BATCH else torch.cat((x, x[:1].expand(BATCH-n, -1)))), n


def _sync(x):
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    return time.perf_counter()


def _live(ops, models, reader, x, draw, path):
    key, depth, blocks, packed = path
    width = 4*len(blocks)
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
        torch.cuda.reset_peak_memory_stats(x.device)
        resident = torch.cuda.memory_allocated(x.device)
    start = time.perf_counter()
    panel = width_roll.bank(ops, models, x, draw, depth, blocks, history=False, packed=packed)
    split = _sync(x)
    # This argument requests one endpoint. All three learned clock features
    # have been zeroed by the caller and checked at entry.
    d = budget.visible(reader, x, panel.y, panel.e, width, 42)
    choice = d.choose()
    answer = panel.y[torch.arange(BATCH, device=x.device), choice]
    end = _sync(x)
    peak = torch.cuda.max_memory_allocated(x.device) if x.is_cuda else 0
    reserved = torch.cuda.max_memory_reserved(x.device) if x.is_cuda else 0
    if not torch.isfinite(d.score).all() or not torch.isfinite(panel.e).all():
        raise ValueError("nonfinite live rollout " + key)
    # Neither the audit copy nor host comparisons are included in the timer.
    output = tuple(t.cpu().numpy() for t in (panel.y, panel.e, choice, answer))
    return output, dict(total=end-start, generation=split-start, reader=end-split,
                        peak=peak, extra=peak-resident if x.is_cuda else 0, reserved=reserved)


def _audit(output, reference, n, path):
    key, _, blocks, packed = path
    y, e, choice, answer = (t[:n] for t in output)
    grids, energy, pick = reference
    shape = n, 4*len(blocks)
    if (grids.shape != y.shape or grids.shape[:2] != shape or grids.dtype != np.uint8
            or energy.shape != e.shape or energy.shape != shape or energy.dtype != np.float32
            or not np.isfinite(energy).all() or pick.shape != (n,) or pick.dtype.kind not in "ui"
            or pick.min() < 0 or pick.max() >= shape[1]):
        raise ValueError("invalid unpadded reference " + key)
    changed = (y != grids).any(-1)
    different = (energy != e)
    if not packed and (changed.any() or different.any()):
        raise ValueError("canonical grids or energies did not replay for " + key)
    target = grids[np.arange(n), pick]
    return dict(grids_changed=int(changed.sum()), layouts_changed=int(changed.any(1).sum()),
                energies_changed=int(different.sum()), max_energy_delta=float(np.abs(e-energy).max()),
                choices_changed=int((choice != pick).sum()), answers_changed=int((answer != target).any(-1).sum()))


def _summarize(path, times, changes, rows):
    _, depth, blocks, packed = path
    widths = 4*len(blocks)
    groups = 1 if packed else len(blocks)
    totals = {k:np.array([entry[k] for entry in times]) for k in ("generation", "reader", "total")}
    if not all(np.isfinite(v).all() and (v>0).all() for v in totals.values()):
        raise ValueError("invalid device time")
    ms = {k:float(v.sum()*1000/rows) for k,v in totals.items()}
    # SAMPLE deliberately includes the half-full final batch. Show the
    # measured sample average and, separately, a 62:1 full-to-tail estimate.
    projection = {k:float((v[:-1].mean()*62 + v[-1])*1000/ROWS) for k,v in totals.items()}
    counts = {k:sum(item[k] for item in changes) for k in
              ("grids_changed","layouts_changed","energies_changed","choices_changed","answers_changed")}
    same = not counts["choices_changed"] and not counts["answers_changed"]
    return dict(width=widths, steps=widths*depth, logical_depth=depth,
                executed_depth=groups*depth, serial_step_calls=groups*(depth+12*(depth//42)),
                solver_blocks=list(blocks), native_packed=packed, sequential_groups=groups,
                layouts=rows, batches=len(times), candidates=rows*widths, warmup_replay=True,
                executed_steps=len(times)*BATCH*widths*depth, ms_per_layout=ms,
                projected_full_pass_ms_per_layout=projection,
                median_batch_ms=float(1000*np.median(totals["total"])),
                p95_batch_ms=float(1000*np.quantile(totals["total"],.95)),
                peak_bytes=max(t["peak"] for t in times), extra_bytes=max(t["extra"] for t in times),
                peak_reserved_bytes=max(t["reserved"] for t in times),
                timing_matches_scored_choices=same,
                paired_with_scored_policy=same and not counts["grids_changed"] and not counts["energies_changed"],
                max_energy_delta=max(c["max_energy_delta"] for c in changes), **counts)


@torch.no_grad()
def measure(ops, models, reader, tokens, draw_fn, getbank):
    """Measure one solver ordering and its original frozen local reader.

    getbank(key, batch_index) returns CPU NumPy (grids, energies, choice)
    on *unpadded* layouts for the first common draw. All comparisons are
    against that fixed canonical archive, including the native packed runs.
    """
    if (len(models) != 3 or tokens.ndim != 2 or tokens.shape != (ROWS, math.prod(reader.shape))
            or tokens.dtype != torch.int32 or reader.training or reader.arm != "private"
            or reader.clock.any() or any(p.dtype != torch.float32 for p in reader.parameters())
            or torch.is_inference_mode_enabled()):
        raise ValueError("expected three solvers, int32 layouts and a clock-blind FP32 private reader")
    policies = paths()
    times = {p:[] for p in policies}
    changes = {p:[] for p in policies}
    rows = 0
    with torch.autocast(tokens.device.type, enabled=False):
        x, _ = _batch(tokens, 0)
        draw = draw_fn(0)
        start = _sync(tokens)
        warm = {p:_live(ops, models, reader, x, draw, p)[0] for p in policies}
        warmup = _sync(tokens)-start
        for offset, index in enumerate(SAMPLE):
            x, n = _batch(tokens, index)
            rows += n
            draw = draw_fn(index)
            reference = {p[0]:getbank(p[0], index) for p in policies if not p[3]}
            for p in policies[offset:]+policies[:offset]:
                output, timing = _live(ops, models, reader, x, draw, p)
                if offset == 0:
                    if not all(np.array_equal(a,b) for a,b in zip(warm[p],output,strict=True)):
                        raise ValueError("warmup replay failed for " + p[0])
                times[p].append(timing)
                changes[p].append(_audit(output, reference[p[0]], n, p))
            if offset == 0:
                del warm
    result = dict(batch=BATCH, batches=list(SAMPLE), sampled_rows=rows,
                  padded_rows=BATCH*len(SAMPLE)-rows, warmup_seconds=warmup,
                  canonical={}, packed={},
                  timing="Synchronized device input through returned device grid. Generation includes "
                         "the terminal energy and grid. Reader includes deduplication and selection. "
                         "Sample ms include padding. The separate projection weights 62 full batches "
                         "and one tail batch. Neither is a measured full pass. No host audit or grading.",
                  depth="Logical depth is the trajectory length. Executed depth sums sequential groups. "
                        "Serial step calls also count both halves of each split 12-step tail.",
                  pairing="Compare with the canonical first draw on the timed rows only. A changed "
                          "winner or grid invalidates pairing with scored accuracy.")
    for p in policies:
        result["packed" if p[3] else "canonical"][p[0]] = _summarize(p,times[p],changes[p],rows)
    return result
