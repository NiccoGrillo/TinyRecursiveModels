"""Immutable records of the first four attempts, independent of generator arm.

Only the objective and sampler receive the separately stored strict flags.
The deployment-side generator consumes the rounded probability records used
here, but never sees answer keys or flags.
"""
import json
from pathlib import Path
import time

import torch

from backbone import fresh, step, energy
from branches import load_base, prime, SEEDS
from feedback import strict, verify, SCORER
from io_utils import table, digest, manifest, save_json
from models.losses import log_stablemax


HERE = Path(__file__).resolve().parent
FILES = ("pg.py", "pg_cache.py", "backbone.py", "branches.py", "proposal.py",
         "feedback.py", "io_utils.py", "validation.json")
HASH = {"train": "4e92f2132c189fc8f2bd6c5fbdf0d3e9dad65e41477b8b7ae2e1ae32900a0c61",
        "dev": "a97c3fb3dec4a609fc3b622c81b85a2ff4d48df333c4f8b1d0f8a93b21188a4b"}
RANGES = {"train": (16384, 65536), "dev": (768, 1024)}
SOURCES, DEPTH, BATCH, SHARD = 4, 42, 16, 1024
READS = (18, 30, 42)


def signature(seed):
    for split, (_, end) in RANGES.items():
        m = manifest(split)
        if m["sha256"] != HASH[split] or m["rows"] != end:
            raise ValueError("expected original conditional-path training inputs")
    return dict(seed=seed, solver=list(SEEDS[seed]), scorer=SCORER, data=HASH,
                ranges={k: list(v) for k, v in RANGES.items()}, clocks=list(READS),
                batch=BATCH, sources=SOURCES, shard=SHARD,
                files={name: digest(HERE / name) for name in FILES})


def key(seed, split, start):
    return 36100000 + seed * 100000 + (70000 if split == "dev" else 0) + start


def embeddings(base, tokens, k):
    return base.input_embeddings(tokens).repeat(k, 1, 1)


@torch.no_grad()
def source_bank(base, tokens, draw, k=SOURCES):
    """Public first wave, lane-major internally and batch-major on return."""
    torch.cuda.manual_seed(draw)
    x = embeddings(base, tokens, k)
    z = fresh(base, x)
    records = []
    for t in range(1, DEPTH+1):
        z = step(base, z, x)
        if t in READS:
            raw = base.decode(z)
            records.append(log_stablemax(raw.double(), -1).exp().half())
    def unpack(a):
        return a.unflatten(0, (k, len(tokens))).transpose(0, 1).contiguous()
    # Preserve the decoder's actual winner before rounding stored probabilities.
    return dict(p=unpack(torch.stack(records, -2)),
                grid=unpack(raw.argmax(-1).byte()), energy=unpack(energy(base, z, x)))


def collect(data, run, seed):
    verify()
    config = signature(seed)
    save_json(run / "config.json", config)
    base = load_base(data, seed).cuda().eval()
    prime(base)
    files = []
    begin = time.monotonic()
    for split, (lo, hi) in RANGES.items():
        inputs, labels = (table(data, split, field) for field in ("question", "answer"))
        for start in range(lo, hi, SHARD):
            stop = min(start+SHARD, hi)
            boxes = []
            for idx in range(start, stop, BATCH):
                x, y = inputs[idx:idx+BATCH], labels[idx:idx+BATCH]
                bank = source_bank(base, x, key(seed, split, idx))
                if idx == lo:
                    check = source_bank(base, x, key(seed, split, idx))
                    if not all(torch.equal(bank[n], check[n]) for n in bank):
                        raise RuntimeError("initial native source replay diverged")
                bank["valid"] = strict(x, y, bank["grid"].transpose(0, 1)[None])[0].T.contiguous()
                boxes.append(bank)
            chunk = {n: torch.cat([b[n] for b in boxes]) for n in boxes[0]}
            if not (torch.isfinite(chunk["p"]).all() and torch.isfinite(chunk["energy"]).all()):
                raise ValueError("nonfinite solver record")
            hit = chunk["valid"]
            f = run / f"{split}_{start}.pt"
            torch.save({n: v.cpu() for n, v in chunk.items()}, run / "saving.tmp")
            (run / "saving.tmp").replace(f)
            entry = dict(split=split, start=start, stop=stop, file=f.name, sha=digest(f),
                         none=int((~hit.any(1)).sum()), mixed=int((hit.any(1) & ~hit.all(1)).sum()))
            files.append(entry)
            status = dict(config=config, files=files, seconds=round(time.monotonic()-begin, 3))
            if len(files) == 1:
                # The audit may run concurrently. Fitting requires all shards.
                save_json(run / "ready.json", status)
            save_json(run / "progress.json", status)
            print("sources", entry, status["seconds"])
    save_json(run / "done.json", status)
    print("complete", run.name, len(files))


def load_bank(data, cache, seed, partial=False):
    """Hash and verify every file before loading. Return batch-major GPU tensors."""
    name = "ready.json" if partial else "done.json"
    status = json.loads((cache / name).read_text())
    if status["config"] != signature(seed):
        raise ValueError("cache/source provenance mismatch")
    expected = [(s, a, min(a+SHARD, hi)) for s, (lo, hi) in RANGES.items()
                for a in range(lo, hi, SHARD)]
    if partial:
        expected = expected[:1]
    loaded = {}
    for (s, a, b), f in zip(expected, status["files"], strict=True):
        file = cache / f"{s}_{a}.pt"
        if (f["split"], f["start"], f["stop"], f["file"], f["sha"]) != (s, a, b, file.name, digest(file)):
            raise ValueError("cache coverage or digest mismatch")
        chunk = torch.load(file, map_location="cpu", weights_only=True)
        shapes = {"p": (b-a, SOURCES, 900, len(READS), 6), "grid": (b-a, SOURCES, 900),
                  "valid": (b-a, SOURCES), "energy": (b-a, SOURCES)}
        if {k: tuple(v.shape) for k, v in chunk.items()} != shapes:
            raise ValueError("invalid record shapes")
        lo, hi = RANGES[s]
        if s not in loaded:
            n = b-lo if partial else hi-lo
            loaded[s] = {k: torch.empty((n, *v.shape[1:]), dtype=v.dtype, device="cuda")
                         for k, v in chunk.items()}
            for k, field in (("x", "question"), ("y", "answer")):
                loaded[s][k] = table(data, s, field)[lo:lo+n].contiguous()
        for k, v in chunk.items():
            loaded[s][k][a-lo:b-lo].copy_(v)
    return loaded
