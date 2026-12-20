"""One Isambard job. Lock both selector pairs before opening the test puzzles."""
import copy
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from ..answer_archive.reader import objective
from ..decision_stability.model import load_model, read_config, sha256
from .panel import Grid, Panel, Scalar, WORK, baselines, generate

SEEDS = (17, 53)
STEPS = 4800
BATCH = 64
TRAIN, DEV, TEST = 32768, 4096, 32768


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def save(path, d):
    path.write_text(json.dumps(d, indent=2, allow_nan=False)+"\n")


def array(x):
    return torch.as_tensor(x, device="cuda")


def draw(p, labels, mixed, rng):
    n = BATCH//2
    take = torch.cat((torch.randint(len(p.x), (n,), device=p.x.device, generator=rng),
                      mixed[torch.randint(len(mixed), (n,), device=p.x.device, generator=rng)]))
    coins = torch.rand(BATCH, 9, device=p.x.device, generator=rng)
    symbols = torch.cat((torch.arange(2, device=p.x.device).expand(BATCH, -1),
                         coins.argsort(-1)+2), dim=1)
    return p.rows(take).renamed(symbols), labels[take]


@torch.no_grad()
def collect(model, x, serial):
    chunks, controls = [], {}
    for i in range(0, len(x), BATCH):
        p, extra = generate(model, x[i:i+BATCH], serial=serial)
        chunks.append(p)
        for k, v in extra.items():
            controls.setdefault(k, []).append(v)
        if i % 4096 == 0:
            print("collect", serial, i, len(x), now())
    p = Panel(x, torch.cat([c.grids for c in chunks]), torch.cat([c.features for c in chunks]))
    if not torch.isfinite(p.features).all():
        raise ValueError("nonfinite solver features")
    return p, {k: torch.cat(v) for k, v in controls.items()}


@torch.no_grad()
def choose(net, panels):
    result = []
    for i in range(0, len(panels.x), BATCH):
        d = net(panels.rows(slice(i, i+BATCH)))
        result.append(d.choose())
    return torch.cat(result)


def grade(which, exact):
    return exact.gather(1, which[:, None]).squeeze(1)


def fit(run, name, cls, seed, p, labels, dev, dev_y):
    t = now()
    torch.manual_seed(seed)
    rng = torch.Generator(device=p.x.device).manual_seed(3000+seed)
    mixed = (labels.any(1) & ~labels.all(1)).nonzero().flatten()
    if len(mixed) == 0:
        raise ValueError("training panel lacks mixed sets")
    net = cls().to(p.x.device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), betas=(.9, .95), lr=.0008, weight_decay=.01)
    log = []
    for step in range(1, STEPS+1):
        batch, hit = draw(p, labels, mixed, rng)
        opt.zero_grad(set_to_none=True)
        loss, _ = objective(net(batch), hit)
        loss.backward()
        lr = .0008*min(1., step/200)*(.55+.45*math.cos(math.pi*max(0, step-200)/(STEPS-200)))
        opt.param_groups[0]["lr"] = lr
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for a, b in zip(ema.parameters(), net.parameters()):
                a.lerp_(b, .01)
        if step in (1, 200, 1200, 2400, 3600, STEPS):
            if not (torch.isfinite(loss) and norm > 0):
                raise ValueError("inactive or invalid reader gradient")
            counts = int(grade(choose(ema, dev), dev_y).sum())
            log.append(dict(step=step, loss=float(loss.detach()), grad=float(norm),
                            dev_exact=counts, seconds=now()-t))
            print(name, log[-1])
    path = run/(name+".pt")
    torch.save(ema.state_dict(), path)
    return ema, dict(path=path.name, sha=sha256(path), seed=seed, curve=log,
                     params=sum(v.numel() for v in ema.parameters()))


@torch.no_grad()
def benchmark(model, net, x):
    from .panel import inputs
    b = inputs(x)

    def call(k):
        if k == "branch":
            p, _ = generate(model, x)
            return p.grids[torch.arange(len(x), device=x.device), net(p).choose()]
        s = model.initial(b)
        for _ in range(k):
            s, z = model.step(s, b)
        return z.argmax(-1).byte()

    keys = ["branch", model.config.halt_max_steps, WORK]
    times = {str(k): [] for k in keys}
    for i in range(16):
        for k in keys[i % 3:]+keys[:i % 3]:
            start = now()
            call(k)
            elapsed = now()-start
            if i >= 4:
                times[str(k)].append(elapsed)
    return times


def main(data, run):
    if (run.name != os.environ["SLURM_JOB_ID"] or "GH200" not in torch.cuda.get_device_name()
            or not torch.cuda.is_available()):
        raise RuntimeError("Isambard only")
    t = now()
    cfg = read_config(data/"all_config.yaml", dict(seq_len=81, vocab_size=11,
                                                   num_puzzle_identifiers=1), BATCH)
    if not 0 < cfg["halt_max_steps"] <= WORK:
        raise ValueError("native horizon")
    model = load_model(cfg, data/"step_16275", "cuda")
    meta = dict(job=run.name, config=cfg, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                inputs=(data/"source.sha256").read_text(), code=sha256(run/"code.txt"),
                train=TRAIN, dev=DEV, test=TEST, batch=BATCH, steps=STEPS, seeds=SEEDS)
    print("config", meta)
    save(run/"config.json", meta)
    with np.load(data/"train.npz", allow_pickle=False) as d:
        x, y = [array(d[k][:TRAIN+DEV]) for k in ("x", "y")]
        used = set(d["ids"].tolist())
    p, _ = collect(model, x, False)
    exact = (p.grids == y[:, None]).all(-1)
    train, dev = p.rows(slice(TRAIN)), p.rows(slice(TRAIN, None))
    meta.update(train_available=int(exact[:TRAIN].any(1).sum()),
                train_mixed=int((exact[:TRAIN].any(1) & ~exact[:TRAIN].all(1)).sum()),
                dev_available=int(exact[TRAIN:].any(1).sum()), collect_seconds=now()-t)
    print("train", meta["train_available"], meta["train_mixed"], meta["collect_seconds"])
    nets, fits = {}, {}
    for seed in SEEDS:
        for cls in (Grid, Scalar):
            name = cls.__name__.lower()+str(seed)
            nets[name], fits[name] = fit(run, name, cls, seed, train, exact[:TRAIN], dev, exact[TRAIN:])
    meta.update(fits=fits, times=benchmark(model, nets["grid17"], dev.x[:BATCH]))
    save(run/"frozen.json", meta)
    with np.load(data/"fresh.npz", allow_pickle=False) as d:
        x = array(d["x"])
        if x.shape != (TEST, 81) or not used.isdisjoint(d["ids"].tolist()):
            raise ValueError("test split")
    p, controls = collect(model, x, True)
    choices = baselines(p)
    choices.update({k: choose(net, p) for k, net in nets.items()})
    pred = run/"choices.npz"
    np.savez_compressed(pred, **{k: v.cpu().numpy() for k, v in choices.items()},
                        grids=p.grids.cpu().numpy(),
                        **{"serial"+str(k): v.cpu().numpy() for k, v in controls.items()})
    meta.update(locked=sha256(pred))
    print("predictions locked", meta["locked"])
    with np.load(data/"fresh.npz", allow_pickle=False) as d:
        target = array(d["y"])
    exact = (p.grids == target[:, None]).all(-1)
    flags = {k: grade(v, exact) for k, v in choices.items()}
    flags.update({"serial"+str(k): (v == target).all(-1) for k, v in controls.items()})
    flags.update(available=exact.any(1), parents=exact[:, ::3].any(1),
                 mixed=exact.any(1) & ~exact.all(1),
                 different=(p.grids != p.grids[:, :1]).any(2).any(1))
    out = run/"flags.npz"
    np.savez_compressed(out, **{k: v.cpu().numpy() for k, v in flags.items()},
                        hits=exact.cpu().numpy(),
                        **{"index_"+k: v.cpu().numpy().astype("uint8") for k, v in choices.items()})
    meta.update(counts={k: int(v.sum()) for k, v in flags.items()}, flags=sha256(out),
                peak_bytes=torch.cuda.max_memory_allocated(), seconds=now()-t)
    save(run/"done.json", meta)
    print("done", meta["counts"], meta["seconds"])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
