"""Fit the registered fully adapted Sudoku policies and score the selected checkpoints."""
import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.parallel_hypotheses_worlds.native import batch_for, load_adapter, sha
from .model import ARMS
from .strong import StrongReasoner
from .train import BATCH, HERE, SEEDS, atomic, evaluate, loss, read_data


def fit(args, data, seed, rates, steps, select, objective_fn=loss):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    fixed = load_adapter(args.weights, args.config, device)
    model = StrongReasoner(load_adapter(args.weights, args.config, device), args.arm, frozen_adapter=fixed)
    groups = model.parameter_groups(*rates)
    params = [p for group in groups for p in group["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=.01)
    rng = torch.Generator().manual_seed(seed + 13861)
    x, y, w, _ = data["train"]
    history, gradients, recent = [], {}, []
    best, state, chosen = None, None, 0
    for step in range(steps + 1):
        if step:
            model.train()
            i = torch.randint(len(x), (BATCH,), generator=rng)
            out = model(x[i])
            objective = objective_fn(out["logits"], y[i], w[i])
            opt.zero_grad(set_to_none=True)
            objective.backward()
            if step == 1:
                gradients = {k: float(p.grad.norm()) if p.grad is not None else None
                             for k, p in model.named_parameters() if p.requires_grad}
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            recent.append(float(objective.detach()))
        if step % 96 == 0 and (step or select):
            score = evaluate(model, data["cal"], 128)
            key = (score["exact"], -score["ce"])
            history.append(dict(step=step, cal_exact=key[0], cal_ce=-key[1],
                                train_ce=float(np.mean(recent)) if recent else None))
            print(args.arm, seed, rates, history[-1], flush=True)
            recent.clear()
            if select and (best is None or key > best):
                best, state, chosen = key, model.trainable_state(), step
    if select:
        model.load_trainable(state)
    return model, dict(seed=seed, rates=rates, selected_step=chosen if select else steps,
                       history=history, first_gradients=gradients, trainable=sum(p.numel() for p in params))


@torch.no_grad()
def native_reference(model, data):
    rows = {}
    for split in ("dev", "ood"):
        x, y, _, ids = data[split]
        rows[split] = []
        for i in range(0, len(x), BATCH):
            b = batch_for(x[i:i+BATCH])
            a = model.frozen_adapter
            s = a.initial(b)
            for _ in range(10):
                s, logits = a.step(s, b)
            correct = (logits.argmax(-1) == y[i:i+BATCH]).all(1).tolist()
            rows[split].extend(dict(id=k, exact=v) for k,v in zip(ids[i:i+BATCH],correct))
    return rows


@torch.no_grad()
def latency(model, x):
    times = {}
    for n in (1, BATCH):
        model(x[:n])
        torch.cuda.synchronize()
        samples = []
        for _ in range(12):
            start = perf_counter()
            model(x[:n])
            torch.cuda.synchronize()
            samples.append(1000*(perf_counter()-start))
        times[n] = statistics.median(samples)
    return times


def main():
    p = argparse.ArgumentParser()
    for k in ("data","fresh","weights","config","out"):
        p.add_argument("--"+k, required=True, type=Path)
    p.add_argument("--arm", choices=ARMS, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    assert sha(args.weights) == "533999676a1d44bdb84205461b55ecf1719f238cad2c2af699de78128e3dbf7f"
    assert sha(args.fresh) == json.loads((HERE/"fresh-manifest.json").read_text())["file_sha256"]
    data = read_data(args.data, "sudoku")
    old_ids = {i for split in data.values() for i in split[3]}
    with np.load(args.fresh, allow_pickle=False) as fresh:
        for split in ("dev","ood"):
            ids = fresh[split+"_ids"].tolist()
            assert len(ids) == len(set(ids)) == 384 and not old_ids.intersection(ids)
            old_ids.update(ids)
            x, y = [torch.as_tensor(fresh[split+"_"+k], device="cuda", dtype=torch.long) for k in ("x","y")]
            data[split] = (x,y,(x==1).float(),ids)
    trials = []
    for rates in ((1e-6,1e-4),(1e-5,3e-4)):
        model, stats = fit(args,data,17,rates,96,False)
        trials.append(stats)
        del model
    def rank(stats):
        score = stats["history"][-1]
        return score["cal_exact"], -score["cal_ce"]
    rates = max(trials,key=rank)["rates"]
    atomic(args.out/"tuning.json",dict(trials=trials,chosen=rates))
    for seed in SEEDS:
        model, stats = fit(args,data,seed,rates,768,True)
        model.eval()
        ck = args.out/f"seed-{seed}.pt"
        torch.save(model.trainable_state(), ck)
        stats.update(checkpoint_sha=sha(ck),macro_work=model.macro_work,serial_depth=model.serial_depth,
                     held={s:evaluate(model,data[s],intervene=args.arm=="communicate") for s in ("dev","ood")})
        if seed == 17:
            stats["latency_ms"] = latency(model,data["dev"][0])
            if args.arm == "communicate":
                stats["native_ten"] = native_reference(model,data)
        atomic(args.out/f"seed-{seed}.json",stats)
        del model
    atomic(args.out/"result.json",dict(task="sudoku",arm=args.arm,rates=rates,data_sha=sha(args.data),
           fresh_sha=sha(args.fresh),weights_sha=sha(args.weights),config_sha=sha(args.config),
           gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == "__main__":
    main()
