"""Frozen width, depth and causal comparisons. Launch through run.slurm after all training."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from backbone import released, checked, WEIGHTS, energy
from io_utils import sources, save_json, start, table, manifest, digest
from metrics import score
from protocol import ARMS, CHUNK, SEEDS, STEPS
from solver import Solver

SCORER = "4692a13c8df179f04ed85babfae00a78a20856d10713d7217f0ecd351c0bf585"
DRAWS = {17:345611,53:345643}


def load_fit(data, run, fit, mode):
    if not fit.isdecimal() or mode not in ("full","cross","self"):
        raise ValueError("unregistered policy")
    folder = run.parent / fit
    done = json.loads((folder/"done.json").read_text())
    config = json.loads((folder/"config.json").read_text())
    arm, seed = config["arm"], config["seed"]
    if (arm not in ARMS or seed not in SEEDS or (mode != "full" and arm != "exchange") or
            config["release"] != WEIGHTS or config["train"] != manifest("train")["sha256"] or
            config["steps"] != STEPS or done["steps"] != STEPS):
        raise ValueError("wrong fit")
    code = sources()
    for key in ("solver.py", "protocol.py", "memory.py", "backbone.py", "LOCK.md",
                "io_utils.py", "validation.json", "run.slurm"):
        if code[key] != config["code"][key]:
            raise ValueError(f"{key} changed")
    path = checked(folder/f"ema_{STEPS}.pt", done["ema_sha"])
    state = torch.load(path, weights_only=True, map_location="cpu")
    if (state["step"] != STEPS or json.loads(json.dumps(state["config"])) != config or
            any(state[n]!=done[n] for n in ("arm","seed","schedule_sha","layouts","sync_rows"))):
        raise ValueError("EMA metadata")
    model = Solver(released(data), arm).cuda()
    if json.loads(json.dumps(model.base.config.model_dump())) != config["base"]:
        raise ValueError("wrong EBR config")
    model.load_state_dict(state["ema"], strict=True)
    return model.eval(), dict(arm=arm, seed=seed, ema_sha=done["ema_sha"],
                              schedule_sha=done["schedule_sha"], fit=fit, mode=mode)


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def batch(model, boards, k, depths, mode, root, capture=True):
    """Synchronized solver and selector times. Archive and CPU scoring are separate."""
    begin = clock()
    torch.cuda.manual_seed(root)
    state = model.start(boards, k)
    records, work = [], 0.
    for i in range(1, max(depths)//CHUNK+1):
        torch.cuda.manual_seed(root+i)
        result = model(boards, state, mode=mode)
        state = result.state
        if i*CHUNK not in depths:
            continue
        mid = clock()
        work += mid-begin
        x = model.inputs(boards,k)
        values = energy(model.base, state.z, x).view(k,len(boards)).T.contiguous()
        grid = result.logp.argmax(-1).transpose(0,1).byte().contiguous()
        winner = values.argmin(1)
        answer = grid[torch.arange(len(boards), device=boards.device),winner]
        duration = clock()-mid
        if not torch.isfinite(values).all() or not torch.isfinite(result.logp).all():
            raise FloatingPointError("nonfinite endpoint")
        record = dict(core=work, read=duration)
        if capture:
            record.update(pred=grid.cpu().numpy(), energy=values.cpu().numpy(),
                          winner=winner.cpu().numpy(), chosen=answer.cpu().numpy())
        records.append(record)
        if i*CHUNK < max(depths):
            begin = clock()
    return records


def collect(model, x, mode, draw, k, size, depths):
    """One exact packing across all rival models including crossed donor reads."""
    if len(x)%size or any(d%CHUNK for d in depths):
        raise ValueError("incomplete pack")
    shape = len(depths),len(x),k
    grids = np.empty((*shape,900), np.uint8)
    values = np.empty(shape, np.float32)
    winners = np.empty(shape[:-1], np.uint8)
    latency = np.zeros((len(depths), 2))
    peak_start = clock()
    torch.cuda.reset_peak_memory_stats()
    for i in range(0,len(x),size):
        rows = slice(i,i+size)
        records = batch(model,x[rows],k,depths,mode,draw+100*(i//size))
        for d,r in enumerate(records):
            grids[d,rows], values[d,rows], winners[d,rows] = r["pred"], r["energy"], r["winner"]
            if not np.array_equal(r["pred"][np.arange(size),r["winner"]],r["chosen"]):
                raise ValueError("selector mismatch")
            latency[d] += r["core"], r["read"]
        if (i+size)%512 == 0:
            print("width", k, "layouts", i+size, "seconds", round(clock()-peak_start,3))
    if not np.array_equal(values.argmin(-1), winners):
        raise ValueError("minimum energy mismatch")
    hashes = {}
    for w in (1,4,8,k):
        if w <= k:
            # Hash arrays, never save grids in public evidence.
            whole = hashlib.sha256(grids[:,:,:w].tobytes())
            whole.update(values[:,:,:w].tobytes())
            hashes[str(w)] = whole.hexdigest()
    stats = dict(k=k, rows=len(x), batch=size, depths=depths, draw=draw,
                 latency_s=latency.tolist(), prefix_sha=hashes,
                 total_seconds=clock()-peak_start, peak_bytes=torch.cuda.max_memory_allocated())
    return (grids,values,winners), stats


def benchmark(model, x, draw):
    """Standalone wall clock and throughput at a common batch of four."""
    timings = {}
    for k in (1,2,4,8,16,32):
        batch(model,x[:4],k,(168,),"full",draw+10000,False)
        torch.cuda.reset_peak_memory_stats()
        times = []
        for i in range(12):
            r, = batch(model,x[4*i:4*i+4],k,(168,),"full",draw+100*i,False)
            times.append([r["core"], r["read"]])
        timings[str(k)] = dict(batch=4, measurements_s=times, peak_bytes=torch.cuda.max_memory_allocated())
    return timings


def evaluate(data, run, fit, mode):
    start(run, 9197)
    model, meta = load_fit(data, run, fit, mode)
    draw = DRAWS[meta["seed"]]
    dev = table(data,"dev","question")
    x = table(data, "test", "question")
    if len(x) != 8192:
        raise ValueError("test count")
    result = {}
    if mode == "full":
        meta["standalone"] = benchmark(model,dev,draw+300000)
    settings = [("main",len(x),8,16,(42,84,168),draw)]
    if mode == "full":
        settings.append(("wide",1024,32,4,(42,84,168),draw+100000))
        if model.arm == "plain":
            settings.append(("serial",1024,1,16,(168,336,672),draw+200000))
    for label,n,k,b,depths,root in settings:
        batch(model,dev[:b],k,(42,),mode,root+99999,False)
        result[label],meta[label] = collect(model,x[:n],mode,root,k,b,depths)
    # No evaluation answer or route checks before all candidate choices.
    from evaluators import maze_path
    checked(Path(maze_path.__file__), SCORER)
    y = table(data, "test", "answer").cpu().numpy()
    questions = x.cpu().numpy()
    arrays = {}
    for name,(pred,e,w) in result.items():
        n = pred.shape[1]
        scores = score(pred, questions[:n], y[:n], maze_path)
        arrays.update({name+"_"+key:value for key,value in dict(**scores,energy=e,winner=w).items()})
    np.savez_compressed(run/"outcomes.npz", **arrays)
    # Keep raw predictions in private storage for paired failure analysis.
    np.savez_compressed(run/"private.npz", **{n:t[0] for n,t in result.items()})
    meta.update(code=sources(), test_sha=manifest("test")["sha256"], scorer=SCORER, job=run.name,
                scoring=digest(Path(__file__).with_name("SCORING.md")),
                outcomes_sha=digest(run/"outcomes.npz"), grids_sha=digest(run/"private.npz"))
    save_json(run/"predict.json",meta)
    print("complete",fit,mode,meta["outcomes_sha"])


if __name__ == "__main__":
    data,run,fit,mode = sys.argv[1:]
    evaluate(Path(data),Path(run),fit,mode)
