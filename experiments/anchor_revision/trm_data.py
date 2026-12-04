"""Extract frozen native readouts on checksum-verified whole-board cohorts."""
import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from experiments.decision_stability.model import load_model, read_config, sha256

MACROS = (1, 2, 4, 6, 8)
SPLITS = {"fit": ("train", 768), "cal": ("cal", 128), "dev": ("dev", 256)}


def parser():
    result = argparse.ArgumentParser()
    for name in ("weights", "config", "data", "out"):
        result.add_argument("--" + name, type=Path, required=True)
    result.add_argument("--device", default="mps")
    result.add_argument("--batch", type=int, default=8)
    return result


def setup(args):
    manifest = Path(__file__).parents[1] / "parallel_hypotheses_learned/sudoku-manifest.json"
    assert sha256(args.data) == json.loads(manifest.read_text())["file_sha256"]
    assert sha256(args.weights) == "20e9dc7ebf83b9b41a8b3f58f5fd94ee3a7eb0b0d245bdeeb14e2f1488d1daaf"
    config = read_config(args.config, dict(seq_len=81, vocab_size=11, num_puzzle_identifiers=1), args.batch)
    return load_model(config, args.weights, args.device), np.load(args.data, allow_pickle=False)


def batch_for(x, device):
    return dict(inputs=torch.as_tensor(x, device=device, dtype=torch.int32),
                puzzle_identifiers=torch.zeros(len(x), device=device, dtype=torch.int32))


def warm(adapter, x, device):
    batch = batch_for(x, device)
    state = adapter.initial(batch)
    readouts = []
    for step in range(1, MACROS[-1] + 1):
        state, logits = adapter.step(state, batch)
        if step in MACROS:
            readouts.append(logits.float().cpu().numpy().astype(np.float16))
    return state, batch, np.stack(readouts, axis=1)


@torch.inference_mode()
def main():
    args = parser().parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    adapter, data = setup(args)
    files = {}
    start = time.monotonic()
    for split, (key, n) in SPLITS.items():
        x, y, ids = (data[key + "_" + k][:n] for k in ("x", "y", "ids"))
        chunks = [warm(adapter, x[i:i + args.batch], args.device)[2] for i in range(0, n, args.batch)]
        path = args.out / (split + ".npz")
        np.savez_compressed(path, x=x, y=y, ids=ids, logits=np.concatenate(chunks))
        files[split] = sha256(path)
        print(split, files[split], flush=True)
    (args.out / "extraction.json").write_text(json.dumps(dict(files=files, macros=MACROS,
        source=sha256(__file__), data=sha256(args.data), weights=sha256(args.weights),
        config=sha256(args.config), device=args.device, platform=platform.platform(),
        torch=torch.__version__, seconds=time.monotonic()-start), indent=2) + "\n")


if __name__ == "__main__":
    main()
