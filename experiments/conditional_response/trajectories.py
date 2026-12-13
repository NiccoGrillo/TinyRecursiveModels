"""Take a paired intervention inside an unmodified trained TRM."""
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.anchor_revision.trm_data import batch_for, parser, setup
from experiments.decision_stability.model import State, sha256

HERE = Path(__file__).parent
SIZES = {"train": 2048, "cal": 256, "fresh": 512}


def probability(logits):
    """Native StableMax over all eleven classes, retaining the nine digit masses."""
    z = logits.float()
    s = torch.where(z >= 0, z + 1, (1 - z.clamp_max(0)).reciprocal())
    return (s / s.sum(-1, keepdim=True))[..., 2:]


def choose(x, p):
    value, digit = p.sort(dim=-1, descending=True, stable=True)
    gap = (value[..., 0] - value[..., 1]).masked_fill(x != 1, torch.inf)
    pivot = gap.argmin(-1)
    pair = digit[torch.arange(len(x)), pivot, :2] + 2
    return pivot, pair


def macro(model, state, batch, count):
    for _ in range(count):
        state, logits = model.step(state, batch)
    return state, logits


def duplicate(state):
    return State(state.z_H.repeat_interleave(2, 0), state.z_L.repeat_interleave(2, 0))


def prepare(model, x, device):
    batch = batch_for(x, device)
    state, z3 = macro(model, model.initial(batch), batch, 3)
    state, z4 = model.step(state, batch)
    p4 = probability(z4).cpu()
    pivot, pair = choose(torch.as_tensor(x, device="cpu"), p4)
    branch_x = np.repeat(x, 2, axis=0)
    branch_x[np.arange(len(branch_x)), pivot.repeat_interleave(2).numpy()] = pair.flatten().numpy()
    private = batch_for(branch_x, device)
    first, z1 = model.outer_step(duplicate(state), private)
    features = dict(p3=probability(z3).cpu(), p4=p4, pivot=pivot, pair=pair,
                    first=probability(z1).cpu().unflatten(0, (len(x), 2)))
    return state, batch, first, private, features


def release(model, first, private, batch):
    state = first
    for _ in range(2):
        state, _ = model.outer_step(state, private)
    original = {key: value.repeat_interleave(2, 0) for key, value in batch.items()}
    state, logits = model.step(state, original)
    return state, logits, original


def capture(model, x, device, verify=False):
    state, batch, first, private, features = prepare(model, x, device)
    branches, scores, repeated = release(model, first, private, batch)
    n = len(x)
    features["deep"] = probability(scores).cpu().unflatten(0, (n, 2))
    if verify:
        native, _ = model.step(duplicate(state), private)
        restored, gold = model.step(native, repeated)
        for actual, expected in ((branches.z_H, restored.z_H), (branches.z_L, restored.z_L), (scores, gold)):
            if not torch.equal(actual, expected):
                raise ValueError("High-state and native macro paths disagree")
    return features


def read_public(args, split, train):
    if split == "fresh":
        path = args.out / "fresh.npz"
        manifest = json.loads((HERE / "cohort.json").read_text())
        if sha256(path) != manifest["held_sha"]:
            raise ValueError("Fresh cohort digest mismatch")
        with np.load(path) as data:
            return data["x"], data["ids"]
    n = SIZES[split]
    return train[split + "_x"][:n], train[split + "_ids"][:n]


@torch.inference_mode()
def main():
    arg = parser()
    arg.add_argument("--split", choices=SIZES, nargs="+", required=True)
    args = arg.parse_args()
    model, data = setup(args)
    for name in args.split:
        start = perf_counter()
        x, ids = read_public(args, name, data)
        chunks = []
        for off in range(0, len(x), args.batch):
            chunks.append(capture(model, x[off:off+args.batch], args.device, verify=off == 0))
            if len(chunks) % 32 == 0:
                print(name, off + args.batch, round(perf_counter()-start, 2), flush=True)
        arrays = {key: torch.cat([c[key] for c in chunks]).numpy() for key in chunks[0]}
        path = args.out / (name + "-effects.npz")
        np.savez_compressed(path, x=x, ids=ids, **arrays)
        record = dict(n=len(x), weights=sha256(args.weights), config=sha256(args.config),
                      source=sha256(__file__), inputs=sha256(args.data if name != "fresh" else args.out/"fresh.npz"),
                      torch=torch.__version__, platform=platform.platform(), device=args.device,
                      batch=args.batch, high_macro_parity=True, archive=sha256(path),
                      seconds=perf_counter()-start)
        (args.out/(name+"-effects.json")).write_text(json.dumps(record, indent=2)+"\n")
        print(name, record, flush=True)


if __name__ == "__main__":
    main()
