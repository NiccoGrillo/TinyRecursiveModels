"""Calibration-only test of matching the released TRM's answer loss."""
import argparse
from pathlib import Path

import torch

from models.losses import stablemax_cross_entropy
from .strong_train import fit
from .train import SEEDS, atomic, read_data


def stable(logits,y,w):
    return (stablemax_cross_entropy(logits,y)*w).sum()/w.sum()


def main():
    parser = argparse.ArgumentParser()
    for k in ("weights","config","data","out"):
        parser.add_argument("--"+k,required=True,type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    data = read_data(args.data,"sudoku")
    results = {}
    for arm in ("communicate","serial"):
        args.arm = arm
        results[arm] = []
        for seed in SEEDS:
            model,stats = fit(args,data,seed,(1e-6,1e-4),384,True,objective_fn=stable)
            results[arm].append(stats)
            atomic(args.out/"loss-control.json",results)
            del model


if __name__ == "__main__":
    main()
