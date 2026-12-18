"""Standalone full-wave inference API for the replication policies.

Pass a full 1,024-row wave, the frozen TRM and the fitted networks. No targets.
The CLI checks every standalone mode against the joint run on calibration.
"""
from time import perf_counter
import numpy as np
import torch

from experiments.adaptive_depth.replicate import arguments
from experiments.adaptive_depth.roll import atomic
from .bank import init, sources, read
from .evaluate import fits, signature
from .replicate import FULL, WIDTH, SIZE, FILES, solve, reference, verify, check_direct


def plan(name):
    if name not in FULL:
        raise ValueError(f"Unknown policy {name!r}")
    # The locked joint scheduler obtains trial readouts from the current arm.
    # Single policies that consume them must execute their own first pair.
    use_reference = name in ("current","mean-fixed") or name.startswith(("parent-","pooled-"))
    reads = ()
    if name.startswith(("parent-","pooled-","other-","omit-")) and name!="omit-current":
        reads = (2,)
    if name.startswith("early-"):
        reads = (0,)
    elif name.startswith("double-"):
        reads = (0,2)
    return use_reference,reads


def _run(model,x,nets,name):
    if x.shape!=(SIZE,81):
        raise ValueError(f"Expected a wave of {SIZE} puzzles with 81 tokens each")
    use_reference,reads = plan(name)
    if use_reference:
        out = reference(model,x,nets,(name,),"shift-4")
        charges = [len(out["fork"]["rows"])] if reads else []
    else:
        out = solve(model,x,nets,(name,))
        charges = [len(out["info"][t]["ids"]) for t in reads]
    paid = sum(((n+WIDTH-1)//WIDTH)*WIDTH for n in charges)
    result = dict(grid=out["grid"][0],confidence=out["best"][0].cpu().numpy(),
                  work=out["work"][0],physical_steps=WIDTH*out["calls"],
                  reads=sum(charges),physical_reads=paid)
    return result,out,use_reference


@torch.inference_mode()
def run_policy(model,x,nets,name):
    """Return the grid, confidence and actual charges for one 16-pool wave.

    Same input convention and frozen networks as in the study. The evaluation
    scheduler expects at least one recipient at step 10, as in the fixed cohorts.
    """
    return _run(model,x,nets,name)[0]


@torch.inference_mode()
def main():
    a = arguments()
    start = perf_counter()
    model,base,meta = init(a)
    nets = fits(a.out.parent)
    cal,_ = read(a,"cal",base)
    x = cal[:SIZE]
    joint = solve(model,x,nets,FULL)
    verify(joint)
    meta.update(sources=sources((*FILES,"policy.py","policy.slurm")),
                rows=len(x),split="cal",checks={})
    for i,k in enumerate(FULL):
        item,q,old = _run(model,x,nets,k)
        check_direct(joint,q,k,old)
        assert np.array_equal(item["grid"],joint["grid"][i])
        assert np.array_equal(item["confidence"],joint["best"][i].cpu().numpy())
        assert np.array_equal(item["work"],joint["work"][i])
        meta["checks"][k] = dict(grid=signature(item["grid"]),confidence=signature(item["confidence"]),
                work=int(item["work"].sum()),physical_steps=item["physical_steps"],
                reads=item["reads"],physical_reads=item["physical_reads"])
        print("verified",k,round(perf_counter()-start,1),flush=True)
    meta.update(seconds=perf_counter()-start,peak_cuda=torch.cuda.max_memory_allocated())
    atomic(a.out/"policy.json",meta)


if __name__=="__main__":
    main()
