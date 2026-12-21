"""Frozen EBR replay. Seal every candidate bank and choice before opening labels."""
import hashlib
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

if __package__:
    from . import confidence
    from ..live_budget.adaptive import (BATCH, advance, answer, begin, deploy as reader_deploy,
                                       finish, observe, prefix, read)
else:
    import confidence
    from adaptive import (BATCH, advance, answer, begin, deploy as reader_deploy,
                          finish, observe, prefix, read)


HERE = Path(__file__).resolve().parent
N, START, REPS = 8192, 451687, 24
TEST = "92db265f3cae4edfa0a431a35ff0efe8875aad52ff02cb0cb70c821e91076af6"
REFERENCE = "9707276"
RECEIPTS = {
    17: "13abb734288b300ed4c744234849c08e878b370c43e54ac5ec049980d224e620",
    53: "9e025941a8401bef3e36c1c97eefb92d6b002e56d64362d9ace5b02a1022d762",
}
STREAMS = {17: 15100017, 53: 15100053}
CLOCKS = (42, 84, 168)
METHODS = ("short", "full")
NATIVE = ("first42", "first84", "first168", "energy42", "energy84", "terminal", "archive")
TIMED = ("energy42", "terminal", "archive", "full")
VARIANTS = ((17, 17), ("released", 17), ("released", 53), (53, 53))
PACKAGE = ("native.py", "native.slurm", "queue_native.sh", "README.md",
           "confidence.py", "CONFIDENCE.md")


def require(test, message):
    if not test:
        raise ValueError(message)


def native_choices(energy):
    """Global clock-major indices. Minimum energy chooses first occurrence on ties."""
    require(energy.ndim == 2 and energy.shape[1] == 24, "expected eight lanes at three clocks")
    index = torch.arange(0, 24, 8, device=energy.device).expand(len(energy), 3)
    minimum = index + energy.unflatten(1, (3, 8)).argmin(2)
    return torch.cat((index, minimum, energy.argmin(1, keepdim=True)), 1).byte()


@torch.no_grad()
def collect(ops, base, readers, x, draw):
    """One draw of eight starts, no intervention, two separate reader calls per fit."""
    require(len(x) == BATCH and len(readers) == 4, "wrong panel or number of fits")
    state, first = prefix(ops, base, x, draw)
    early = [read(m, x, first, 8, 42) for m in readers]
    early_ids = torch.stack([d.choose() for d in early], 1)
    full = finish(ops, base, state, first)
    late = [read(m, x, full, 8, 168) for m in readers]
    full_ids = torch.stack([d.choose() for d in late], 1)
    return dict(grids=full.y, e=full.e, choice=torch.stack((early_ids, full_ids), 1).byte(),
                early_score=torch.stack([d.score for d in early], 1),
                full_score=torch.stack([d.score for d in late], 1),
                native=native_choices(full.e))


@torch.no_grad()
def observed(ops, base, readers, x, draw, check_native=None):
    """Keep the original rollout intact. Additional controls run after final selection."""
    watch = confidence.ObserveDecoder(base)
    batch = collect(ops, watch, readers, x, draw)
    diagnostics = confidence.summarize(x, batch["grids"], watch.logits(len(x)), check_native)
    return batch, diagnostics


@torch.no_grad()
def deploy(ops, base, reader, x, draw, method):
    """Actual standalone work. Terminal EBR never computes the earlier readouts."""
    if method == "full":
        return reader_deploy(ops, base, reader, x, draw, method)
    if method == "terminal":
        state = begin(ops, base, x, draw)
        for seg in range(1, 5):
            state = advance(ops, base, state, seg)
        bank = observe(ops, base, state)
    else:
        require(method in ("energy42", "archive"), "unregistered timing method")
        state, bank = prefix(ops, base, x, draw)
        if method == "archive":
            bank = finish(ops, base, state, bank)
    return answer(bank, bank.e.argmin(1))


def preflight(ops, base, readers, x, draw):
    from collect import simulate
    from models.losses import log_stablemax
    a = collect(ops, base, readers, x, draw)
    watched, _ = observed(ops, base, readers, x, draw, log_stablemax)
    require(all(torch.equal(a[key], watched[key]) for key in a), "observer changed replay")
    e, y, _ = simulate(base, x, draw)
    require(torch.equal(y, a["grids"]) and torch.equal(e, a["e"]), "original archive mismatch")
    last_e, last_y, _ = simulate(base, x, draw, archive=False)
    require(torch.equal(last_e, e[:, 16:]) and torch.equal(last_y, y[:, 16:]),
            "terminal-only replay mismatch")
    for j, reader in enumerate(readers):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ref = reader(x, y, e)
        require(torch.equal(ref.choose(), a["choice"][:, 1, j].long())
                and torch.equal(ref.score, a["full_score"][:, j]), "reader parity")
    rows = torch.arange(BATCH, device=x.device)
    for j, name in enumerate(TIMED):
        result = deploy(ops, base, readers[j], x, draw, name)
        choice = a["choice"][:, 1, j] if name == "full" else a["native"][:, NATIVE.index(name)]
        require(torch.equal(result, y[rows, choice.long()]), "standalone parity "+name)
    return dict(seed=draw, native=True, terminal=True, standalone=TIMED, full_choices=len(readers),
                observer=True, stablemax=True)


def benchmark(ops, base, readers, dev, stream):
    result = {name: dict(seconds=[], extra_bytes=[]) for name in TIMED}
    torch.cuda.synchronize()
    for i in range(REPS):
        x = dev[i*BATCH:(i+1)*BATCH]
        start = i % len(TIMED)
        for method in TIMED[start:]+TIMED[:start]:
            torch.cuda.reset_peak_memory_stats()
            pre = torch.cuda.memory_allocated()
            tick = time.perf_counter()
            y = deploy(ops, base, readers[i % 4], x, stream+100*i, method)
            torch.cuda.synchronize()
            result[method]["seconds"].append(time.perf_counter()-tick)
            result[method]["extra_bytes"].append(torch.cuda.max_memory_allocated()-pre)
            del y
        if not (i+1) % len(TIMED):
            print("timed", i+1, flush=True)
    return result


def same(a, b, label):
    require(a.dtype == b.dtype and np.array_equal(a, b), "prior replay failed: "+label)


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def match_previous(arr, pred, previous, grids, choices):
    """Verify every returned early and full grid, ID and grade, including failed answers."""
    ids = arr["choice"]
    n = len(pred)
    require(ids.shape == (n, 2, 4) and ids.dtype == np.uint8 and pred.shape == (n, 24, 900)
            and pred.dtype == np.uint8 and (ids[:, 0] < 8).all() and (ids[:, 1] < 24).all(),
            "bad replay dimensions or indices")
    require(grids.shape == (n, 6, 4, 900) and choices.shape == (n, 6, 4), "prior grid shape")
    same(ids, choices[:, :2], "sealed indices")
    same(ids, previous["choice"][:, :2], "group indices")
    rows = np.arange(n)[:, None, None]
    selected = pred[rows, ids]
    same(selected, grids[:, :2], "selected bytes")
    for key in ("strict", "shortest", "exact"):
        same(arr[key][rows, ids], previous[key][:, :2], key)
    return dict(matched=True, checked=ids.size, selected_sha=array_sha(selected),
                choice_sha=array_sha(ids))


def prior_path(root, seed):
    return root/"jobs"/REFERENCE/str(seed)/REFERENCE


def check_inputs(root, code):
    from io_utils import digest
    from live import config
    for seed, sha in RECEIPTS.items():
        path = prior_path(root, seed)
        require(digest(path/"score.json") == sha, "wrong historical job receipt")
        ref = config(path/"score.json")
        require(ref["job"] == REFERENCE and ref["seed"] == seed and ref["root"] == STREAMS[seed]
                and ref["table"] == TEST and ref["n"] == N and ref["batch"] == BATCH
                and ref["methods"][:2] == list(METHODS), "prior run differs")
        for name, value in code.items():
            if name not in PACKAGE:
                require(ref["code"][name] == value, "drift in frozen dependency "+name)
        # Only byte hashes here. All semantic reads of prior choices wait for the four seals.
        for file, key in (("private", "grids"), ("selections", "selections"), ("groups", "groups")):
            require(digest(path/(file+".npz")) == ref[key+"_sha"], "prior file changed: "+file)


def replay(root, arr, pred, info):
    from io_utils import digest
    from live import config
    seed = info["seed"]
    path = prior_path(root, seed)
    require(digest(path/"score.json") == RECEIPTS[seed], "changed replay receipt")
    ref = config(path/"score.json")
    for key in ("ema", "solver_sha", "fit", "fit_sha", "scorer", "readers", "root", "table"):
        require(info[key] == ref[key], "changed deployment "+key)
    with (np.load(path/"private.npz", allow_pickle=False) as g,
          np.load(path/"selections.npz", allow_pickle=False) as s,
          np.load(path/"groups.npz", allow_pickle=False) as a):
        parity = match_previous(arr, pred, a, g["grids"], s["choice"])
    return dict(job=REFERENCE, receipt_sha=RECEIPTS[seed], groups_sha=ref["groups_sha"],
                selections_sha=ref["selections_sha"], grids_sha=ref["grids_sha"], **parity)


def generate(ops, base, readers, tokens, stream):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tick = time.monotonic()
    arr, extra = {}, {}
    for i in range(0, N, BATCH):
        draw = stream+100*(i//BATCH)
        batch, diagnostics = observed(ops, base, readers, tokens[i:i+BATCH], draw)
        for target, values in ((arr, batch), (extra, diagnostics)):
            for key, tensor in values.items():
                raw = tensor.cpu().numpy()
                if key not in target:
                    target[key] = np.empty((N, *raw.shape[1:]), dtype=raw.dtype)
                target[key][i:i+BATCH] = raw
        del batch, diagnostics, values, tensor
        if not i or not (i+BATCH) % 512:
            print("recorded", i+BATCH, round(time.monotonic()-tick, 2), flush=True)
    seconds = time.monotonic()-tick
    peak = torch.cuda.max_memory_allocated()
    require(all(np.isfinite(arr[key]).all() for key in ("e", "early_score", "full_score")),
            "invalid energy or reader scores")
    require(np.isfinite(extra["ranks"]).all() and np.isfinite(extra["pooled"]).all()
            and np.array_equal(extra["ranks"][:, :4], extra["pooled"][:, :4]),
            "invalid decoder confidence scores")
    return arr, extra, seconds, peak


def supplement(run, info, extra, digest, save_json):
    """Bind the auxiliary decisions to the primary grid file before scoring."""
    np.savez_compressed(run/"confidence.npz", **extra)
    keys = ("job", "seed", "root", "clocks", "table", "grids_sha", "selections_sha", "code", "n", "batch")
    receipt = {key: info[key] for key in keys}
    receipt.update(controls=confidence.CONTROLS, confidence_sha=digest(run/"confidence.npz"))
    save_json(run/"confidence.json", receipt)
    return digest(run/"confidence.json")


def seal(root, run, seed, draw_seed, code, readers, hashes, dev, tokens):
    import backbone
    from branches import load_base, prime, SEEDS
    from feedback import SCORER
    from history import FIT_SEEDS
    from io_utils import digest, save_json
    from live import FIT, RECEIPT
    run.mkdir()
    shutil.copyfile(run.parent/"environment.json", run/"environment.json")
    data = root/"data"
    stream = STREAMS[draw_seed]
    print("start", run.name, stream, flush=True)
    if seed == "released":
        base = backbone.released(data).requires_grad_(False)
        solver_sha = backbone.WEIGHTS
    else:
        require(seed == draw_seed, "unpaired solver seed")
        base = load_base(data, seed)
        solver_sha = SEEDS[seed][1]
    base = base.cuda().eval()
    with torch.enable_grad():
        prime(base)
    audit = preflight(backbone, base, readers, dev[:BATCH], stream+100000)
    save_json(run/"audit.json", audit)
    timing = benchmark(backbone, base, readers, dev, stream+110000)
    save_json(run/"timing.json", timing)
    arr, extra, seconds, peak = generate(backbone, base, readers, tokens, stream)
    pred = arr.pop("grids")
    np.savez_compressed(run/"selections.npz", **arr)
    np.savez_compressed(run/"private.npz", grids=pred)
    info = dict(job=run.parent.name, seed=seed, root=stream, readers=FIT_SEEDS,
                n=N, batch=BATCH, table=TEST, fit=FIT, fit_sha=RECEIPT, ema=hashes,
                solver_sha=solver_sha, scorer=SCORER, code=code, timing=timing, audit=audit,
                seconds=seconds, peak_bytes=peak, methods=METHODS, native=NATIVE, clocks=CLOCKS,
                selections_sha=digest(run/"selections.npz"), grids_sha=digest(run/"private.npz"))
    save_json(run/"sealed.json", info)
    extra_sha = supplement(run, info, extra, digest, save_json)
    print("sealed", run.name, info["selections_sha"], info["grids_sha"], extra_sha, flush=True)
    return digest(run/"sealed.json"), extra_sha


def grade(root, run, receipt, x, y):
    from evaluators import maze_path
    from io_utils import digest, save_json
    from live import config
    from metrics import score
    require(digest(run/"sealed.json") == receipt, "seal changed")
    info = config(run/"sealed.json")
    require(digest(run/"selections.npz") == info["selections_sha"]
            and digest(run/"private.npz") == info["grids_sha"], "selection or grids changed")
    with np.load(run/"selections.npz", allow_pickle=False) as a:
        arr = dict(a)
    with np.load(run/"private.npz", allow_pickle=False) as g:
        pred = g["grids"]
    arr.update({k: v[0] for k, v in score(pred[None], x, y, maze_path).items()})
    parity = None if info["seed"] == "released" else replay(root, arr, pred, info)
    np.savez_compressed(run/"groups.npz", **arr)
    save_json(run/"score.json", dict(**info, parity=parity, groups_sha=digest(run/"groups.npz")))
    print("verified", run.name, flush=True)


@torch.no_grad()
def main(root, top):
    import live
    from feedback import verify
    from io_utils import digest, save_json, start, table
    start(top, START)
    verify()
    files = sorted(p for p in HERE.iterdir() if p.is_file() and p.name != "hashes.txt")
    code = {p.name: digest(p) for p in files}
    check_inputs(root, code)
    data = root/"data"
    path = data/"test.csv"
    fresh = live.config(HERE/"value.json")["test"]
    require(fresh["sha256"] == digest(path) == TEST and fresh["rows"] == N == live.N
            and fresh["seed"] == 8053631 and fresh["excludes"] == 209944
            and BATCH == 16 and live.FIT_SEEDS == (17, 53, 79, 107), "wrong panel")
    readers, hashes = live.models(root/"readers"/live.FIT)
    dev = table(data, "dev", "question")
    x = live.field(path, "question")
    tokens = torch.as_tensor(x.copy(), dtype=torch.int64, device="cuda")
    seals, extra_seals = {}, {}
    for seed, draw_seed in VARIANTS:
        name = f"released{draw_seed}" if seed == "released" else str(seed)
        seals[name], extra_seals[name] = seal(root, top/name, seed, draw_seed, code, readers, hashes,
                                               dev, tokens)
    save_json(top/"seals.json", seals)
    save_json(top/"confidence_seals.json", extra_seals)
    for name, sha in extra_seals.items():
        file = top/name/"confidence.json"
        require(digest(file) == sha and digest(top/name/"confidence.npz")
                == live.config(file)["confidence_sha"], "supplement changed")
    # First semantic access to a held-out answer or old returned prediction.
    target = live.field(path, "answer")
    for name, sha in seals.items():
        grade(root, top/name, sha, x, target)
    print("complete", top.name, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
