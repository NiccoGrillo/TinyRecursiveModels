"""Slurm fit and independent scoring for the frozen 8x42 Maze archive."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

if __package__:
    from ..answer_archive.reader import objective
    from ..history_control.history import FIT_SEEDS, STEPS, model_for, plan
    from .challengers import ARMS, DEEP, METHODS, NO_ENERGY, Challenger, active_parameters, early
else:
    from reader import objective
    from history import FIT_SEEDS, STEPS, model_for, plan
    from challengers import ARMS, DEEP, METHODS, NO_ENERGY, Challenger, active_parameters, early

HERE = Path(__file__).resolve().parent
BANK = "90af5c665c3519a435eed989103ce7ae3dbf57badfc1f6e326cee8e8c1a384c6"
REFERENCE = "ab0b384a95e8a643996174afc7d7a742b52874ca519e2c50b180fed39bf80c95"
TABLE = "f0d362f4438d94284859b25d570c2c0efabed45b14adb340099eb0763eee8a35"
SHARDS = {
    "9685004": "c3f957e70873355e84964101cb94dba43181193c4ad8391083a0a790b0bba32c",
    "9685343": "129ba7eb339dfc07cb9f8c49ee49cb4de424e7869a236dd0095385ffb74525f6",
    "9685349": "e4e401e5a8696554c99c5f2418b537cdca64925537a0d86b081ae4173970ada4",
    "9685353": "de787cfb1463b06ea36fb8b1ceb7088bdbb22dadfc9b73e8e16c286a42390958"
}
BATCH, HALF, EMA, PEAK, WARM = 16, 8192, .99, .001, 150
START = 92451
ALPHABET = "# SGo"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path, expected=None):
    if expected is not None:
        require(digest(path) == expected, "changed " + str(path))
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, sort_keys=True)+"\n")
    tmp.replace(path)


def source():
    code = {name: digest(HERE/name) for name in
            ("challenge.py", "challengers.py", "PLAN.md", "budget.py", "reader.py", "history.py")}
    require(code["budget.py"] == "157b70f7a59a07c187effcb69a7c9d7cde629347418e41971b5018f24e4d9ca5",
            "wrong visible prefix scorer")
    return code


def start(run):
    require(run.name.isdecimal() and run.name == os.environ.get("SLURM_JOB_ID")
            and torch.cuda.is_available() and "GH200" in torch.cuda.get_device_name(), "expected GH200 job")
    torch.manual_seed(START)
    torch.set_float32_matmul_precision("high")
    save(run/"environment.json", dict(job=run.name, seed=START, torch=str(torch.__version__),
         cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), numpy=np.__version__,
         python=platform.python_version(), precision="bf16 autocast, high FP32 matmul"))


def reference(root, code):
    done = read(root/"done.json", REFERENCE)
    cfg = done["config"]
    require(cfg["bank_sha"] == BANK and cfg["steps"] == STEPS and cfg["seeds"] == list(FIT_SEEDS)
            and all(code[k] == cfg["code"][k] for k in ("reader.py", "history.py")), "wrong reference")
    refs = {f["seed"]: f for f in done["fits"] if f["arm"] == "private"}
    require(tuple(refs) == FIT_SEEDS, "reference seeds")
    nets = {}
    for seed, ref in refs.items():
        path = root/f"{seed}_private_{STEPS}.pt"
        require(digest(path) == ref["ema_sha"], "reference EMA")
        raw = torch.load(path, map_location="cpu", weights_only=True)
        require((raw["config"], raw["seed"], raw["step"], raw["arm"], raw["schedule"]) ==
                (cfg, seed, STEPS, "private", ref["schedule"]), "reference provenance")
        net = model_for("private", seed).eval().requires_grad_(False)
        net.load_state_dict(raw["ema"], strict=True)
        nets[seed, "private"] = net
    return refs, nets


def tables(root):
    rows = read(root/"summary.json", BANK)["rows"]
    archives = []
    for split, n in (("train", 8192), ("dev", 256)):
        parts = []
        for i, seed in enumerate((17, 53)):
            r, = [v for v in rows if v["split"] == split and v["seed"] == seed]
            f = root/f"{split}_{seed}.npz"
            require(r["n"] == n and r["first"] == n*i + (256 if split == "dev" else 0)
                    and digest(f) == r["sha"], "archive identity")
            with np.load(f, allow_pickle=False) as z:
                x, y, e, hit = [z[k] for k in ("x", "grids", "energy", "strict")]
            require(x.shape == (n, 900) and y.shape == (n, 24, 900)
                    and e.shape == hit.shape == (n, 24) and hit.dtype == np.bool_
                    and hit.sum() == r["positives"] and np.isfinite(e).all(), "archive shape")
            parts.append((x, y, e, hit))
        archives.append(tuple(torch.as_tensor(np.concatenate(a), device="cuda")
                              for a in zip(*parts, strict=True)))
    return archives


def batch(train, idx, cols, g):
    def transform(y):
        z = y.unflatten(-1, (30, 30))
        if g >= 4:
            z = z.flip(-1)
        return torch.rot90(z, g % 4, (-2, -1)).flatten(-2)
    x, y, e, h = [z.index_select(0, idx) for z in train]
    return (transform(x), transform(y.index_select(1, cols)),
            e.index_select(1, cols), h.index_select(1, cols))


def schedule_update(h, idx, cols, g):
    h.update(bytes((len(cols), g)) + idx.numpy().tobytes() + cols.numpy().tobytes())


def rate(step):
    f = max(0, step-WARM)/(STEPS-WARM)
    return PEAK*min(1., step/WARM)*(.08+.92*(1+math.cos(math.pi*f))/2)


def weight_id(model):
    h = hashlib.sha256()
    for name, w in model.named_parameters():
        h.update(name.encode())
        h.update(w.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def new(seed, name):
    torch.manual_seed(seed+2768)
    return Challenger(name).cuda().to(memory_format=torch.channels_last)


@torch.no_grad()
def development(net, name, dev):
    x, y, e, hit = dev
    picked, missed = [], []
    for i in range(0, len(x), BATCH):
        sl = slice(i, i+BATCH)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw, choice = early(name, net, x[sl], y[sl, :8].contiguous(), e[sl, :8].contiguous())
        picked.append(choice)
        missed.append(~torch.isfinite(raw).all())
    require(not bool(torch.stack(missed).any()), "nonfinite dev score")
    selected = hit.gather(1, torch.cat(picked)[:, None]).flatten()
    baseline = hit.gather(1, e[:, :8].argmin(1, keepdim=True)).flatten()
    return dict(n=len(x), selected=int(selected.sum()), available=int(hit[:, :8].any(1).sum()),
                gains=int((selected & ~baseline).sum()), losses=int((~selected & baseline).sum()))


def fit(train, dev, run, seed, name, ref, cfg):
    net = new(seed, name)
    init = weight_id(net)
    if name in DEEP:
        require(init == ref["initialization"], "deep initialization drift")
    opt = torch.optim.AdamW(net.parameters(), lr=PEAK, betas=(.9, .95), weight_decay=.01, fused=True)
    ema = {k: v.detach().clone() for k, v in net.named_parameters()}
    require(set(ema) == set(net.state_dict()), "untracked state")
    probe = new(seed, name).eval()
    schedule = hashlib.sha256()
    records = []
    tic = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for step, idx, cols, g in plan(train[-1].cpu(), seed):
        schedule_update(schedule, idx, cols, g)
        x, y, e, h = batch(train, idx.cuda(), cols.cuda(), g)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = rate(step)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(x, y, e)
        if step == 1 and name not in NO_ENERGY:
            require(torch.equal(pred.choose(), e.argmin(1)), "initial rank")
        loss, stats = objective(pred, h)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.values()), list(net.parameters()), 1.-EMA)
        records.append(torch.cat((loss.detach().view(1), stats, norm.detach().view(1))))
        if step in (1, 20) or step % 200 == 0:
            row = dict(seed=seed, arm=name, step=step, mean=torch.stack(records).mean(0).tolist(),
                       updates=len(records), seconds=time.monotonic()-tic)
            records.clear()
            if step in (800, 2400, 4800, 7200, STEPS):
                probe.load_state_dict(ema, strict=True)
                row["dev"] = development(probe, name, dev)
                print("progress", seed, name, step, row["dev"], round(row["seconds"], 2))
            with (run/"train.jsonl").open("a") as f:
                print(json.dumps(row, allow_nan=False), file=f)
    require(schedule.hexdigest() == ref["schedule"], "training draws drifted")
    path = run/f"{seed}_{name}_{STEPS}.pt"
    torch.save(dict(ema=ema, config=cfg, seed=seed, arm=name, step=STEPS,
                    schedule=schedule.hexdigest()), run/"saving.tmp")
    (run/"saving.tmp").replace(path)
    return probe, dict(arm=name, seed=seed, steps=STEPS, schedule=schedule.hexdigest(),
                       initialization=init, ema_sha=digest(path), seconds=time.monotonic()-tic,
                       peak_bytes=torch.cuda.max_memory_allocated(), dev=row["dev"])


@torch.no_grad()
def benchmark(nets, dev):
    """Standalone, resident archive to selected grid, excluding solver and I/O."""
    x, y, e, _ = dev
    y, e = y[:, :8].contiguous(), e[:, :8].contiguous()
    rows = torch.arange(BATCH, device=x.device)
    stats = {}
    for name in METHODS:
        net = nets.get((FIT_SEEDS[0], name))
        params = sum(p.numel() for p in net.parameters()) if net is not None else 0
        stats[name] = dict(parameters=params, active=active_parameters(name, net),
                           seconds=[], extra_bytes=[])
    def pick(name, tokens, grids, energy, seed):
        if name == "native":
            return grids[rows, energy.argmin(1)]
        if name == "mode":
            return grids[rows, early(name, None, tokens, grids, energy)[1]]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, choice = early(name, nets.get((seed, name)), tokens, grids, energy)
        return grids[rows, choice]
    # Four rotations of all 11 methods. All methods see each block.
    for j in range(-4, 4*len(METHODS)):
        i = (j % (len(x)//BATCH))*BATCH
        args = x[i:i+BATCH], y[i:i+BATCH], e[i:i+BATCH], FIT_SEEDS[j % 4]
        first = j % len(METHODS)
        for name in METHODS[first:]+METHODS[:first]:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            pre = torch.cuda.memory_allocated()
            tick = time.perf_counter()
            result = pick(name, *args)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-tick
            if j >= 0:
                stats[name]["seconds"].append(elapsed)
                stats[name]["extra_bytes"].append(torch.cuda.max_memory_allocated()-pre)
            del result
    return stats


def config(code):
    return dict(code=code, bank=BANK, reference=REFERENCE, seeds=list(FIT_SEEDS), arms=list(ARMS),
                steps=STEPS, peak=PEAK, warm=WARM, ema=EMA, batch=12, clocks=[42, 84, 168],
                deployment=dict(batch=BATCH, lanes=8, clock=42, methods=list(METHODS)))


def train(run, bank, private):
    start(run)
    cfg = config(source())
    refs, nets = reference(private, cfg["code"])
    data, dev = tables(bank)
    save(run/"config.json", cfg)
    baseline = {str(s): development(nets[s, "private"], "private", dev) for s in FIT_SEEDS}
    fits = []
    for seed in FIT_SEEDS:
        for name in ARMS:
            nets[seed, name], row = fit(data, dev, run, seed, name, refs[seed], cfg)
            fits.append(row)
        save(run/f"finished_{seed}.json", fits[-len(ARMS):])
    timing = benchmark(nets, dev)
    save(run/"done.json", dict(job=run.name, config=cfg, fits=fits, timing=timing, private=baseline))
    print("complete", run.name)


def load_readers(fit_root, private):
    cfg = config(source())
    refs, nets = reference(private, cfg["code"])
    done = read(fit_root/"done.json")
    require(done["config"] == read(fit_root/"config.json") == cfg, "cross-stage config mismatch")
    expected = [(s, a) for s in FIT_SEEDS for a in ARMS]
    for (s, a), record in zip(expected, done["fits"], strict=True):
        path = fit_root/f"{s}_{a}_{STEPS}.pt"
        require((record["seed"], record["arm"], record["steps"], record["schedule"]) ==
                (s, a, STEPS, refs[s]["schedule"]) and digest(path) == record["ema_sha"], "wrong fit")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        require((checkpoint["seed"], checkpoint["arm"], checkpoint["step"],
                 checkpoint["config"], checkpoint["schedule"]) ==
                (s, a, STEPS, cfg, record["schedule"]), "wrong checkpoint")
        net = new(s, a).eval().requires_grad_(False)
        net.load_state_dict(checkpoint["ema"], strict=True)
        nets[s, a] = net
    return nets


def questions(path):
    require(digest(path) == TABLE, "wrong held-out questions")
    translate = bytes(ALPHABET.find(chr(i))+1 for i in range(256))
    with path.open(newline="") as src:
        body = b"".join(row["question"].encode("ascii") for row in csv.DictReader(src))
    x = np.frombuffer(body.translate(translate), np.uint8).reshape((2*HALF, 900))
    require(x.min() > 0, "input alphabet")
    return x


def prefix(root, x):
    meta = read(root/"score.json", SHARDS[root.name])
    require(meta["job"] == root.name and meta["fit_sha"] == REFERENCE and meta["table"] == TABLE
            and meta["batch"] == BATCH and meta["n"] == HALF and meta["fits"] == list(FIT_SEEDS),
            "held-out provenance")
    for filename, key in (("private", "grids_sha"), ("selections", "selections_sha")):
        require(digest(root/(filename+".npz")) == meta[key], "changed sealed archive")
    with np.load(root/"private.npz", allow_pickle=False) as f:
        y = f["grids"][:, :8].copy()
    with np.load(root/"selections.npz", allow_pickle=False) as f:
        e = f["e"][:, :8].copy()
    require(e.shape == (HALF, 8) and np.isfinite(e).all() and y.shape == (HALF, 8, 900)
            and y.dtype == np.uint8 and y.max() < 6, "prefix shape or token")
    offset = meta["offset"]
    return meta, (torch.as_tensor(x[offset:offset+HALF].copy(), device="cuda", dtype=torch.long),
                  torch.as_tensor(y, device="cuda"), torch.as_tensor(e, device="cuda"))


def predict(nets, x, y, e):
    require(len(x) % BATCH == 0, "deployment batch")
    picks, finite = [], []
    for i in range(0, len(x), BATCH):
        sl = slice(i, i+BATCH)
        item = []
        for name in METHODS:
            preds = []
            for s in FIT_SEEDS:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    rank, choice = early(name, nets.get((s, name)), x[sl], y[sl], e[sl])
                preds.append(choice)
                finite.append(torch.isfinite(rank).all())
            item.append(torch.stack(preds, 1))
        picks.append(torch.stack(item, 1).byte())
    require(bool(torch.stack(finite).all()), "nonfinite rank")
    return torch.cat(picks).cpu().numpy()


def outcomes(choice, flags):
    require(choice.shape == (len(flags), len(METHODS), len(FIT_SEEDS)) and choice.dtype == np.uint8
            and flags.shape == (len(flags), 8) and choice.max() < 8 and flags.dtype == np.bool_,
            "choice outside early panel")
    return flags[np.arange(len(flags))[:, None, None], choice]


@torch.no_grad()
def score(run, fit_root, private, test, shards):
    start(run)
    nets = load_readers(fit_root, private)
    x = questions(test)
    require(0 < len(shards) <= 4 and len({p.name for p in shards}) == len(shards), "duplicate shard")
    rows = {}
    for root in shards:
        print("selecting", root.name)
        meta, inputs = prefix(root, x)
        tic = time.monotonic()
        choice = predict(nets, *inputs)
        elapsed = time.monotonic()-tic
        path = run/f"choices_{root.name}.npz"
        np.savez_compressed(path, choice=choice)
        rows[root.name] = dict(seed=meta["seed"], part=meta["part"], shard_sha=SHARDS[root.name],
                               choices_sha=digest(path), seconds=elapsed)
        del inputs
        print("locked", root.name, rows[root.name]["choices_sha"], round(elapsed, 2))
    receipt = dict(job=run.name, fit_sha=digest(fit_root/"done.json"), config=config(source()), rows=rows)
    save(run/"locked.json", receipt)
    # All choices have been written and sealed before opening any candidate labels.
    for root in shards:
        row = rows[root.name]
        meta = read(root/"score.json", SHARDS[root.name])
        path = root/"groups.npz"
        require(digest(path) == meta["groups_sha"], "changed flags")
        with np.load(run/f"choices_{root.name}.npz", allow_pickle=False) as f:
            choice = f["choice"]
        with np.load(path, allow_pickle=False) as f:
            require(np.array_equal(choice[:, 0], np.broadcast_to(f["e"][:, :8].argmin(1)[:, None],
                    (HALF, 4))), "native parity")
            ref = f["short"]
            labels = {m: f[m][:, :8].copy() for m in ("strict", "shortest", "exact")}
        results = {m: outcomes(choice, v) for m, v in labels.items()}
        previous = labels["strict"][np.arange(HALF)[:, None], ref]
        v = results["strict"]
        j = METHODS.index("private")
        row.update(private_choice_delta=int((choice[:, j] != ref).sum()),
                   private_strict_delta=int((v[:, j] != previous).sum()),
                   selected=v.sum(0).tolist(), available=int(labels["strict"].any(1).sum()))
        export = run/f"groups_{root.name}.npz"
        np.savez_compressed(export, **results)
        row["groups_sha"] = digest(export)
        print("checked", root.name, row)
    save(run/"score.json", receipt)
    print("complete", run.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="action", required=True)
    for name, args in (("train", ("run", "bank", "private")),
                       ("score", ("run", "fit_root", "private", "test", "shards"))):
        command = modes.add_parser(name)
        for arg in args:
            command.add_argument(arg, type=Path, **({"nargs": "+"} if arg == "shards" else {}))
    args = vars(cli.parse_args())
    {"train": train, "score": score}[args.pop("action")](**args)
