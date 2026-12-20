"""Frozen EBR reader on native FPRM. One GH200 preflight followed by two half runs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
import yaml

if __package__:
    from ..reader_challenge.challengers import Challenger
    from ..prefix_memory.metrics import score
    from .controls import (ARMS, BATCH, CLOCKS, CONTROLS, DEV_ROOT, LANES, METHODS, ROOT,
                           SEEDS, SIZE, VOCAB, generate, permutations, read, require)
else:
    from challengers import Challenger
    from metrics import score
    from controls import (ARMS, BATCH, CLOCKS, CONTROLS, DEV_ROOT, LANES, METHODS, ROOT,
                          SEEDS, SIZE, VOCAB, generate, permutations, read, require)

HERE = Path(__file__).resolve().parent
N, HALF, DEV_N = 8192, 4096, 64
FIT, TRAIN_STEPS = "9712073", 9600
RECEIPT = "af51bc3a5180b76cea9e2d5418d58dcbcca3add3792156210c6950642a27cc6b"
BANK = "90af5c665c3519a435eed989103ce7ae3dbf57badfc1f6e326cee8e8c1a384c6"
DEV = "a97c3fb3dec4a609fc3b622c81b85a2ff4d48df333c4f8b1d0f8a93b21188a4b"
FRESH = "88bcc51ac0c2abe068bb772b07a90d6703e08bad5bb6381f7b64a16d733950b5"
TEST = "cbe434e04415b507e71c60bf540be99c48a3ef57e286419fbf69ca6acb7c0c1d"
ALPHABET = "# SGo"
CHECKS = {
    "challengers.py": "525e6d02e20e32039af45ef21351ad9c1b07bb56a2a3498ad9a5aa04d8ce2d42",
    "budget.py": "157b70f7a59a07c187effcb69a7c9d7cde629347418e41971b5018f24e4d9ca5",
    "reader.py": "e5b5c48956f4dd7fe3f28959dc1ffb176f58edd80fed1204a2eeae91e0048d96",
    "metrics.py": "faa87422533d902ab38ec75cf6509f9d61e209e40a5a03d60e594fb553b3192d",
    "evaluators/maze_path.py": "4692a13c8df179f04ed85babfae00a78a20856d10713d7217f0ecd351c0bf585",
    "dataset/common.py": "730dc2b1d1ced9791e5c238a53b08fba7453308dda82e5a1ad28c839468377f8",
}
NATIVE = {
    "step_78120": "f7470825b3398e1cc56282e220a8aef7b33cb78cdd156ec27dee0d6f0cbd0c7d",
    "all_config.yaml": "4ccda9ba213553fc569a26ef4091147f12adba83c5e3944cba563708a9b9cadd",
    "models/common.py": "fa749ad9b68ac0852f9cda157baa3a9c2ff8abaee973751b32b7cd010a4cf859",
    "models/config.py": "9e66cfb7d95a28bec4482057d64b128e784471847818c600e599f2a06bffae36",
    "models/layers.py": "b840343defa15008803fee1985ee2bcf74381096623108bcb01534776134c0e4",
    "models/sparse_embedding.py": "9429742ce022918751331acf92c1a9b8d0f2f364e9acef5d71fb81b886c7a2d0",
    "models/transformer.py": "3626c0957a2c7a81faddb16a6d88324cd0d19611d88ed1c103eec5fb00eda7a3",
    "models/losses.py": "f473bed991a89798b8f2d34e2173d1be3e34e9cbc22c38d0902e34a06a0af9d1",
    "models/fixed_point_reasoning/fprm.py": "bd1dfb8f67ecd670b21d0f966098552c37c464b1cdd11224b8c37da18bb5d520",
    "models/fixed_point_reasoning/fprm_config.py": "b3c3be1749991181aa2a4833050bb4f8cde00c2ff9dab36755c3551d60f0f065",
    "models/fixed_point_reasoning/model_utils.py": "adc505f8ad41b8877d0f5d301701f885d842c84666e730d8e720c6092e2578a7",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checked(path, expected):
    require(digest(path) == expected, "source or artifact mismatch: "+str(path))


def load(path, expected=None):
    if expected is not None:
        checked(path, expected)
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, sort_keys=True)+"\n")
    tmp.replace(path)


def source():
    return {f: digest(HERE/f) for f in ("PLAN.md", "transfer.py", "controls.py")}


def config(ema):
    return dict(code=source(), shared=CHECKS, native=NATIVE, fit=FIT, receipt=RECEIPT,
                steps=TRAIN_STEPS, ema=ema, batch=BATCH, lanes=LANES, arms=list(ARMS),
                seeds=list(SEEDS), controls=list(CONTROLS), methods=list(METHODS),
                clocks=list(CLOCKS), root=ROOT, dev_root=DEV_ROOT, feature_clock=42,
                decay=.996, patience=10, cap=35000, fp_thresh=.1, cutoff=.001)


def field(path, key, start, count):
    """Only decode the requested field. No answers in generation or preflight."""
    require(key in ("question", "answer"), "CSV field")
    encode = bytes(ALPHABET.find(chr(i))+1 for i in range(256))
    with path.open(newline="") as src:
        items = [row[key].encode("ascii") for i, row in enumerate(csv.DictReader(src))
                 if start <= i < start+count]
    require(len(items) == count and all(len(row) == SIZE for row in items), "CSV shape")
    result = np.frombuffer(b"".join(items).translate(encode), np.uint8).reshape(count, SIZE)
    require(result.min() > 0 and result.max() <= (4 if key == "question" else 5)
            and (result == 3).sum(1).min() == (result == 3).sum(1).max() == 1
            and (result == 4).sum(1).min() == (result == 4).sum(1).max() == 1,
            "CSV token or endpoint")
    return result.copy()


def native(root, device):
    # NATIVE is the FPRM source, not the EBR or TRM models tree.
    root = root.resolve()
    for name, sha in NATIVE.items():
        checked(root/name, sha)
    sys.path.insert(0, str(root))
    from models.fixed_point_reasoning.fprm import FixedPointReasoningModel_ACTV1
    for name in NATIVE:
        if name.startswith("models/") and name != "models/losses.py":
            mod = sys.modules[name[:-3].replace("/", ".")]
            require(Path(mod.__file__).resolve() == (root/name).resolve(), "shadowed "+name)
    spec = yaml.safe_load((root/"all_config.yaml").read_text())["arch"]
    spec.update(batch_size=LANES*BATCH, seq_len=SIZE, vocab_size=VOCAB,
                num_puzzle_identifiers=1, stepsize_decay_eval=.996,
                decay_patience=10, max_iter_eval=35000)
    net = FixedPointReasoningModel_ACTV1(spec)
    raw = torch.load(root/"step_78120", map_location="cpu", weights_only=True)
    require(all(k.startswith("_orig_mod.model.") for k in raw), "unexpected wrapper")
    net.load_state_dict({k.removeprefix("_orig_mod.model."): v for k, v in raw.items()}, strict=True)
    net = net.to(device).eval().requires_grad_(False)
    net.set_num_iters()
    cfg = net.config
    require(net.max_iter == 35000 and cfg.halting_mechanism == "fixed_point"
            and cfg.forward_dtype == "bfloat16" and not cfg.fixed_init
            and cfg.stepsize_decay_eval == .996 and cfg.decay_patience == 10
            and cfg.fp_thresh == .1 and cfg.additive_noise_std == 0
            and cfg.variational_dropout == cfg.weight_dropout == 0,
            "FPRM configuration drift")
    return net


def readers(root, device):
    require(root.name == FIT, "unexpected training directory")
    done = load(root/"done.json", RECEIPT)
    cfg = done["config"]
    require(done["job"] == FIT and load(root/"config.json") == cfg
            and cfg["bank"] == BANK and cfg["steps"] == TRAIN_STEPS
            and cfg["seeds"] == list(SEEDS) and cfg["clocks"] == [42, 84, 168]
            and all(cfg["code"][k] == CHECKS[k] for k in ("challengers.py", "reader.py", "budget.py")),
            "reader provenance")
    nets, hashes = {}, {}
    for arm in ARMS:
        for seed in SEEDS:
            fit, = [r for r in done["fits"] if (r["arm"], r["seed"]) == (arm, seed)]
            path = root/f"{seed}_{arm}_{TRAIN_STEPS}.pt"
            checked(path, fit["ema_sha"])
            obj = torch.load(path, map_location="cpu", weights_only=True)
            require((obj["arm"], obj["seed"], obj["step"], obj["config"], obj["schedule"]) ==
                    (arm, seed, TRAIN_STEPS, cfg, fit["schedule"]) and fit["steps"] == TRAIN_STEPS,
                    "mismatched EMA")
            net = Challenger(arm).to(device=device, memory_format=torch.channels_last)
            net.load_state_dict(obj["ema"], strict=True)
            nets[arm, seed] = net.eval().requires_grad_(False)
            hashes[path.name] = fit["ema_sha"]
    return nets, hashes


def initialize(args):
    import einops
    import scipy
    import pydantic
    run = args.run
    require(run.name.isdecimal() and run.name == os.environ.get("SLURM_JOB_ID")
            and torch.cuda.is_available() and "GH200" in torch.cuda.get_device_name(),
            "run only via Isambard on one GH200")
    run.mkdir(parents=True, exist_ok=True)
    for name in ("preflight.json", "score.json", "sealed.json", "selections.npz", "private.npz"):
        require(not (run/name).exists(), "run already exists")
    for name, sha in CHECKS.items():
        checked(HERE/name, sha)
    torch.manual_seed(DEV_ROOT)
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high")
    env = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
               cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
               numpy=np.__version__, python=platform.python_version(), scipy=scipy.__version__,
               einops=einops.__version__, pydantic=pydantic.__version__, yaml=yaml.__version__,
               precision="bf16 autocast, high FP32 matmul", deterministic_cudnn=torch.backends.cudnn.deterministic)
    save(run/"environment.json", env)
    device = torch.device("cuda")
    net = native(args.native, device)
    nets, hashes = readers(args.fit, device)
    return net, nets, permutations(device), config(hashes), env


def cpu(bank):
    return {k: v.cpu().numpy() for k, v in bank.items()}


def bank_digest(bank):
    h = hashlib.sha256()
    for k, z in sorted(bank.items()):
        h.update(k.encode())
        h.update(str((z.shape, z.dtype)).encode())
        h.update(z.tobytes())
    return h.hexdigest()


@torch.inference_mode()
def invariant(nets, x, bank):
    """Ensure an arbitrary change to the API's unused energy argument has no effect."""
    placeholder = torch.arange(LANES, device=x.device, dtype=torch.float32)
    placeholder = (701-31*placeholder).expand(len(x), -1)
    for d in range(len(CLOCKS)):
        scores, picks = read(nets, x, bank["grids"][:, d].contiguous(), placeholder)
        require(torch.equal(scores, bank["readers"][:, d])
                and torch.equal(picks, bank["choice"][:, d, -len(ARMS):].long()),
                "reader uses an energy placeholder")


def measured(net, nets, maps, x, seed):
    times = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tick = time.perf_counter()
    bank = generate(net, nets, x, maps, seed, timing=times)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-tick
    peak = torch.cuda.max_memory_allocated()
    data = cpu(bank)
    record = dict(seconds=elapsed, all_selectors_s=times, nonselection_s=elapsed-sum(times),
                  including_copy_s=time.perf_counter()-tick, peak_bytes=peak,
                  steps=data["steps"][0].tolist(), halted=data["halted"][0].tolist())
    return data, record


def preflight(args):
    checked(args.dev, DEV)
    net, nets, maps, cfg, env = initialize(args)
    x = torch.as_tensor(field(args.dev, "question", 0, DEV_N), dtype=torch.long, device="cuda")
    warm = generate(net, nets, x[:BATCH], maps, DEV_ROOT)
    invariant(nets, x[:BATCH], warm)
    original = bank_digest(cpu(warm))
    del warm
    timing = []
    for i in range(DEV_N//BATCH):
        bank, row = measured(net, nets, maps, x[i*BATCH:(i+1)*BATCH], DEV_ROOT+i)
        if i == 0:
            require(original == bank_digest(bank), "non-reproducible FPRM or reader outputs")
        timing.append(row)
        print("preflight", i, row)
    # Normalize for a possible early halt. Include slack for setup, grading and saving.
    per_batch = [r["including_copy_s"]*CLOCKS[-1]/r["steps"][-1] for r in timing]
    mean = float(np.mean(per_batch))*HALF/BATCH
    padded = 300 + 1.4*max(per_batch)*HALF/BATCH
    save(args.run/"preflight.json", dict(job=args.run.name, config=cfg, environment=env, dev=DEV,
         rows=DEV_N, replay_sha256=original, replay_exact=True, energy_invariant=True, timing=timing,
         estimate_half_s=mean, padded_half_s=padded))
    print("estimated seconds for 4096 layouts", round(mean, 1), "with slack", round(padded, 1))


def check_preflight(p, cfg):
    require(p["config"] == cfg and p["dev"] == DEV and p["rows"] == DEV_N
            and p["replay_exact"] is True and p["energy_invariant"] is True
            and len(p["replay_sha256"]) == 64 and len(p["timing"]) == DEV_N//BATCH
            and p["job"].isdecimal() and "GH200" in p["environment"]["device"]
            and 0 < p["estimate_half_s"] < p["padded_half_s"], "invalid development receipt")


def check_fresh(path):
    fresh = load(path, FRESH)
    test = fresh["test"]
    require((test["seed"], test["rows"], test["sha256"]) == (8055631, N, TEST)
            and fresh["previous"]["branch/dev.csv"] == [1024, DEV], "wrong cohort")


def save_npz(path, **items):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as fd:
        np.savez_compressed(fd, **items)
    tmp.replace(path)
    return digest(path)


def grade(grids, x, answer):
    from evaluators import maze_path
    from dataset import common
    checked(Path(maze_path.__file__), CHECKS["evaluators/maze_path.py"])
    checked(Path(common.__file__), CHECKS["dataset/common.py"])
    require(common.MAZE_CHARSET == ALPHABET, "inconsistent token order")
    flags = score(grids.swapaxes(0, 1), x, answer, maze_path)
    return {k: v.swapaxes(0, 1) for k, v in flags.items()}


def check_choices(arrays, first):
    """Audit the stored rules and complete-answer decisions without any labels."""
    rules = arrays["controls"]
    top = rules == rules.max(axis=-1, keepdims=True)
    control = np.where(top, rules[:, :, :1], -np.inf).argmax(-1)
    unique = first == np.arange(LANES)
    learned = np.where(unique[:, :, None, None], arrays["readers"], -np.inf).argmax(-1)
    choice = arrays["choice"]
    require((choice[:, :, 0] == 0).all()
            and (choice[:, :, 1:1+len(CONTROLS)] == control[..., None]).all()
            and np.array_equal(choice[:, :, -len(ARMS):], learned), "rank audit mismatch")


def evaluate(args):
    check_fresh(args.fresh)
    checked(args.test, TEST)
    net, nets, maps, cfg, env = initialize(args)
    prior = args.preflight/"preflight.json"
    pre = load(prior)
    check_preflight(pre, cfg)
    require(pre["environment"] == env, "runtime environment changed from preflight")
    offset = args.half*HALF
    x = field(args.test, "question", offset, HALF)
    tokens = torch.as_tensor(x, device="cuda", dtype=torch.long)
    timing, arrays = [], {}
    start = time.perf_counter()
    for j in range(0, HALF, BATCH):
        seed = ROOT+(offset+j)//BATCH
        data, stats = measured(net, nets, maps, tokens[j:j+BATCH], seed)
        timing.append(stats)
        for key, value in data.items():
            if key not in arrays:
                arrays[key] = np.empty((HALF, *value.shape[1:]), dtype=value.dtype)
            arrays[key][j:j+BATCH] = value
        if not j or (j+BATCH) % 256 == 0:
            print("recorded", offset, j+BATCH, round(time.perf_counter()-start, 1))
    elapsed = time.perf_counter()-start
    grids = arrays.pop("grids")
    run = args.run
    sealed = dict(job=run.name, config=cfg, environment=env, half=args.half, offset=offset, n=HALF,
                  table=TEST, fresh=FRESH, preflight=digest(prior), timing=timing,
                  elapsed_s=elapsed, selections_sha=save_npz(run/"selections.npz", **arrays),
                  grids_sha=save_npz(run/"private.npz", grids=grids))
    save(run/"sealed.json", sealed)
    print("locked predictions", sealed["selections_sha"], sealed["grids_sha"])
    # The first use of any answer is below this seal. No adaptation between halves.
    checked(args.test, TEST)
    flags = grade(grids, x, field(args.test, "answer", offset, HALF))
    check_choices(arrays, flags["first"])
    groups = {k: arrays[k] for k in ("choice", "steps", "halted")}
    sha = save_npz(run/"groups.npz", **groups, **flags)
    save(run/"score.json", dict(**sealed, seal_sha=digest(run/"sealed.json"), groups_sha=sha,
                                total_s=time.perf_counter()-start))
    print("complete", run.name, args.half, sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "evaluate"):
        cmd = modes.add_parser(name)
        for field_name in ("run", "native", "fit"):
            cmd.add_argument(field_name, type=Path)
        if name == "preflight":
            cmd.add_argument("dev", type=Path)
        else:
            for field_name in ("test", "fresh", "preflight"):
                cmd.add_argument(field_name, type=Path)
            cmd.add_argument("half", type=int, choices=(0, 1))
    args = parser.parse_args()
    (preflight if args.command == "preflight" else evaluate)(args)


if __name__ == "__main__":
    main()
