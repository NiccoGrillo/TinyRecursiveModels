"""Extract private probe and continuing-parent forecasts from released Maze FPRM."""
import argparse
import copy
import csv
import gzip
import hashlib
from itertools import islice
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "anchor_revision/maze_followup_results.json.gz"
PATH, SPACE = 5, 2


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(release, device):
    with gzip.open(REFERENCE) as data:
        manifest = json.load(data)["manifest"]["files"]
    for file, expected in manifest.items():
        if digest(release / file) != expected:
            raise ValueError(f"Native release digest differs for {file}")
    sys.path.insert(0, str(release))
    from models.fixed_point_reasoning.fprm import FixedPointReasoningModel_ACTV1

    config = yaml.safe_load((release / "all_config.yaml").read_text())["arch"]
    config.update(batch_size=1, seq_len=900, vocab_size=6, num_puzzle_identifiers=1,
                  max_iter_eval=35000, stepsize_decay_eval=.996, decay_patience=10)
    model = FixedPointReasoningModel_ACTV1(config)
    weights = torch.load(release / "step_78120", map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("_orig_mod.model."): v for k, v in weights.items()}, strict=True)
    model.to(device).eval()
    model.set_num_iters()
    return model, manifest


def probabilities(logits):
    z = logits.double()
    mass = torch.where(z >= 0, 1 + z, 1 / (1 - z))
    p = mass / mass.sum(-1, keepdim=True)
    assert torch.isfinite(p).all()
    return p.numpy()


def run_steps(model, batch, state, count, previous=None):
    """Stop once the native model halts, carrying its last observation forward."""
    z = previous
    for _ in range(count):
        if z is not None and state.halted.item():
            break
        state, out = model(state, batch)
        z = out["logits"][0].float().cpu()
    return state, z


def fork(model, state, scores, pivot, opened):
    """Apply a minimum-norm logit intervention in one cell of the iterate y."""
    hidden = state.inner_carry.z_L_state["y"]
    index = model.inner.puzzle_emb_len + pivot
    old = hidden[0, index].detach().cpu().double()
    weight = model.inner.lm_head.weight.to(hidden.dtype).cpu().double()
    inverse = torch.linalg.pinv(weight)
    original = scores[pivot].double()
    abs_gap = (scores[opened, PATH] - scores[opened, SPACE]).abs()
    margin = max(1., float(np.median(abs_gap.numpy())))
    other = [k for k in range(len(original)) if k not in (PATH, SPACE)]
    center = .5 * float(original[PATH] + original[SPACE])
    high = max(center + .5 * margin, float(original[other].max()) + .5 * margin)
    low = high - margin
    edited = []
    measurements = []
    for on, off in ((PATH, SPACE), (SPACE, PATH)):
        target = original.clone()
        target[on], target[off] = high, low
        delta = inverse @ (target - original)
        child = copy.deepcopy(state)
        y = child.inner_carry.z_L_state["y"]
        y[0, index] = (old + delta).to(y.device, dtype=y.dtype)
        realized = y[0, index].cpu().double() - old
        new = model.inner.lm_head(y)[0, model.inner.puzzle_emb_len:].float().cpu()
        audit = dict(target=on, intended_margin=margin,
                     new_margin=float(new[pivot, on] - new[pivot, off]),
                     norm=float(realized.norm()), other_logit_error=float((new[pivot, other] - original[other]).abs().max()),
                     success=bool(new[pivot].argmax().item() == on and realized.norm().item() > 0))
        assert torch.equal(new[:pivot], scores[:pivot]) and torch.equal(new[pivot + 1:], scores[pivot + 1:])
        assert torch.isfinite(new).all()
        measurements.append(audit)
        edited.append((child, new))
    return edited, measurements


@torch.inference_mode()
def extract(model, x, device):
    torch.manual_seed(0)
    batch = {"inputs": torch.tensor(x[None], device=device),
             "puzzle_identifiers": torch.zeros(1, device=device, dtype=torch.long)}
    opened = x == SPACE
    with torch.device(device), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        state, z4 = run_steps(model, batch, model.initial_carry(batch), 4)
        halted = bool(state.halted.item())
        p4 = probabilities(z4)
        pivot = int(np.where(opened, np.abs(p4[:, PATH] - p4[:, SPACE]), np.inf).argmin())
        children, trials = ([], []) if halted else fork(model, state, z4, pivot, opened)
        rng = torch.mps.get_rng_state() if device.type == "mps" else torch.get_rng_state()
        state, z6 = run_steps(model, batch, state, 2, z4)
        state, z12 = run_steps(model, batch, state, 6, z6)
        probe = []
        if children and all(arm["success"] for arm in trials):
            for child, z in children:
                if device.type == "mps":
                    torch.mps.set_rng_state(rng)
                else:
                    torch.set_rng_state(rng)
                _, response = run_steps(model, batch, child, 2, z)
                probe.append(probabilities(response)[:, PATH])
        contrast = probe[0] - probe[1] if probe else np.zeros(len(x))
    return dict(pivot=pivot, p4=p4, p6=probabilities(z6), p12=probabilities(z12),
                response=contrast, opened=opened, steps=int(state.steps.item()), halted=bool(state.halted.item()),
                trials=json.dumps(trials), input_hash=hashlib.sha256(x.tobytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--timing", action="store_true", help="Benchmark 16 calls on a prior row before running.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    model, pinned = load(args.release.resolve(), device)
    with (args.release / "test.csv").open() as f:
        reader = csv.reader(f)
        next(reader)
        questions = [r[1] for r in islice(reader, 192)]
    assert len(set(questions)) == 192
    ids = [4, 5] if args.timing else list(range(64, 192))
    args.out.mkdir(exist_ok=True, parents=True)
    metadata = dict(files=pinned, source=digest(Path(__file__)), protocol=digest(HERE / "maze_protocol.md"),
                    precision="bfloat16", torch=torch.__version__, device=str(device), seed=0, batch=1,
                    cpu_threads=torch.get_num_threads(), ids=ids)
    for i in ids:
        x = np.array(["# SGo".index(ch) + 1 for ch in questions[i]])
        assert len(x) == 900
        start = time.monotonic()
        result = extract(model, x, device)
        elapsed = time.monotonic() - start
        if not args.timing:
            np.savez_compressed(args.out / f"maze-{i}.npz", **result, seconds=elapsed)
        if args.timing or i % 16 == 15:
            print("row", i, "seconds", round(elapsed, 3), flush=True)
    if not args.timing:
        (args.out / "maze_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
