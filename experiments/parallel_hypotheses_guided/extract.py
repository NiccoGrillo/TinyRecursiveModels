"""Save private clue-only proposals separately from offline reference scoring."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from experiments.parallel_hypotheses_acquisition.study import WEIGHT_SHA, shift_tokens
from experiments.parallel_hypotheses_worlds.native import batch_for, load_adapter, sha, steps


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    for name in ("data", "weights", "config", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
    assert sha(args.weights) == WEIGHT_SHA and sha(args.data) == manifest["data_sha"]
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    adapter = load_adapter(args.weights, args.config, dev)
    records = json.loads(args.data.read_text())
    ids = [r['id'] for r in records]
    assert ids == manifest['ids']
    x = torch.tensor([r['board'] for r in records], device=dev) + 1
    bank = {k: [] for k in ("a", "b", "serial", "raw_a", "raw_b", "raw_serial")}
    timings = dict(pair=0., serial_extra=0.)
    for chunk in x.split(8):
        b = batch_for(torch.cat((chunk, shift_tokens(chunk))))
        torch.cuda.synchronize()
        t = time.perf_counter()
        carry, z = steps(adapter, adapter.initial(b), b, 12)
        torch.cuda.synchronize()
        timings["pair"] += time.perf_counter() - t
        za, zb = z.chunk(2)
        t = time.perf_counter()
        from experiments.parallel_hypotheses_worlds.native import State
        n = len(chunk)
        single = State(carry.z_H[:n], carry.z_L[:n])
        _, zs = steps(adapter, single, batch_for(chunk), 12)
        torch.cuda.synchronize()
        timings["serial_extra"] += time.perf_counter() - t
        for name, v in (("a", za), ("b", zb), ("serial", zs)):
            score = v[..., 2:11].float().log_softmax(-1)
            raw = v.argmax(-1) - 1
            if name == "b":
                score = score.roll(-1, dims=-1)
                raw = torch.where(raw >= 1, (raw - 2) % 9 + 1, raw)
            bank[name].append(score.cpu().numpy())
            bank["raw_" + name].append(raw.cpu().numpy())
    path = args.out / "scores.npz"
    np.savez_compressed(path, ids=ids, **{k:np.concatenate(v) for k, v in bank.items()})
    (args.out / "metadata.json").write_text(json.dumps(dict(timings=timings, scores_sha=sha(path),
        weights_sha=sha(args.weights), config_sha=sha(args.config), data_sha=sha(args.data), source_sha=sha(Path(__file__)),
        torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), peak_bytes=torch.cuda.max_memory_allocated(),
        batch_parents=8), indent=2))


if __name__ == "__main__":
    main()
