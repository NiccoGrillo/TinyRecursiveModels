"""Record native FPRM Maze post-update logits and optimizer diagnostics, before scoring."""
import argparse
import csv
import hashlib
from itertools import islice
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Official FPRM source plus step_78120, all_config.yaml, test.csv")
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--followup", action="store_true", help="Use registered follow-up rows 4..63")
    args = parser.parse_args()
    ids = range(4,64) if args.followup else range(4)
    folder = args.release.resolve()
    sys.path.insert(0, str(folder))
    from models.fixed_point_reasoning.fprm import FixedPointReasoningModel_ACTV1

    cfg = yaml.safe_load((folder / "all_config.yaml").read_text())["arch"]
    cfg.update(batch_size=1, seq_len=900, vocab_size=6, num_puzzle_identifiers=1,
               stepsize_decay_eval=0.996, decay_patience=10, max_iter_eval=35000)
    net = FixedPointReasoningModel_ACTV1(cfg)
    state = torch.load(folder / "step_78120", map_location="cpu", weights_only=True)
    net.load_state_dict({k.removeprefix("_orig_mod.model."): v for k, v in state.items()}, strict=True)
    device = torch.device(args.device)
    net.to(device).eval()
    net.set_num_iters()
    args.out.mkdir(parents=True, exist_ok=True)
    file_names = ["step_78120","all_config.yaml","test.csv","models/fixed_point_reasoning/fprm.py",
                  "models/fixed_point_reasoning/model_utils.py","models/transformer.py","models/layers.py"]
    manifest = dict(files={f:digest(folder/f) for f in file_names}, torch_version=torch.__version__,
                    dtype="bfloat16",device=str(device), seeds=[0]*len(ids), ids=list(ids))
    (args.out / "manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    with (folder / "test.csv").open() as f:
        reader = csv.reader(f)
        next(reader)
        rows = list(islice(reader,ids.start,ids.stop))
        assert len(rows)==len(ids)
    for i, (_, question, solution, _) in zip(ids, rows):
        x, y = (np.array(["# SGo".index(ch)+1 for ch in s]) for s in (question,solution))
        batch = {"inputs":torch.tensor(x[None],device=device),"puzzle_identifiers":torch.zeros(1,dtype=torch.long,device=device)}
        logits, residuals, damping = [], [], []
        start = time.monotonic()
        torch.manual_seed(0)
        with torch.inference_mode(), torch.device(device), torch.autocast(device_type=device.type,dtype=torch.bfloat16):
            carry = net.initial_carry(batch)
            for step in range(1,401):
                carry, out = net(carry,batch)
                logits.append(out["logits"][0].float().cpu().numpy())
                z = carry.inner_carry.z_L_state
                residuals.append(z["residues"].item())
                damping.append(z["stepsize"].item())
                stopped = carry.halted.item()
                if step in (1,10,100,400):
                    print(i,step,round(time.monotonic()-start,2),flush=True)
                if stopped:
                    break
        np.savez_compressed(args.out/f"row-{i}.npz",x=x,y=y,logits=logits,residuals=residuals,damping=damping,stopped=stopped)


if __name__ == "__main__":
    main()
