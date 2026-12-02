"""Compare paired held-out predictions and verify the conditional-code counterexample."""
import argparse
import json
from pathlib import Path

import numpy as np

from .bounded import cases
from .run import SEEDS, answer, donors


def entangled_code(split):
    # This is an analytical baseline for the supervision and bandwidth.
    # Unlike the trained reader it can explicitly combine both operands.
    data, directions = cases(split)
    _, _, _, _, parents, operands, operation, _ = data
    holdout = parents >= 480
    parents, operands, operation = parents[holdout], operands[holdout], operation[holdout]
    directions = directions[holdout]
    first, second = operands.T
    encoded = (first+second) % 4

    def decode(left, right):
        return (left+(1-2*operation)*(right-left)) % 4

    changed, placebo, same = [np.empty(len(first),dtype=int) for _ in range(3)]
    rng = np.random.default_rng(5389)
    for direction in range(4):
        indices = np.flatnonzero(directions==direction)
        d,p = donors(parents[indices],operands[indices],operation[indices])
        changed[indices] = indices[d]
        placebo[indices] = indices[p[:,1]]
        for i in indices:
            candidates = indices[(first[indices]==first[i]) & (second[indices]!=second[i])
                                 & (parents[indices]!=parents[i]) & (operation[indices]==operation[i])]
            same[i] = rng.choice(candidates)
    ordinary = answer(operands,operation)
    return {k:dict(correct=int(mask.sum()),n=len(mask)) for k,mask in {
        "exact":decode(first,encoded)==ordinary,
        "same_first_swap":decode(first,encoded[same])==answer(np.column_stack((first,second[same])),operation),
        "different_first_swap":decode(first,encoded[changed])==answer(np.column_stack((first,second[changed])),operation),
        "same_second_different_first_placebo":decode(first,encoded[placebo])==ordinary,
    }.items()}


def analyze(directory):
    primary = ("exact","patch_A","patch_B","both","placebo_A","placebo_B")
    summary = {}
    for split in (7121,9457):
        fits = []
        for seed in SEEDS:
            stem = directory/f"{split}-{seed}"
            raw = json.loads(stem.with_suffix(".json").read_text())
            row = dict(seed=seed,first_accuracy=raw["first_accuracy"],capable=raw["first_accuracy"][1]==1.,
                       arms={arm:{k:res["metrics"][k]["rate"] for k in primary}
                             for arm,res in raw["arms"].items()})
            with np.load(stem.with_suffix(".npz")) as outcomes:
                assert len(np.unique(outcomes["parent"])) == 96
                rng = np.random.default_rng(8117)
                choices = rng.integers(96,size=(5000,96))
                row["paired"] = {}
                for metric in ("exact","patch_B"):
                    target = outcomes["collision_"+metric].astype(float)
                    for control in ("endpoint","permuted"):
                        delta = target-outcomes[f"{control}_{metric}"]
                        boot = delta.reshape(96,128).mean(1)[choices].mean(1)
                        row["paired"][f"{metric}_vs_{control}"] = dict(mean=float(delta.mean()),
                            interval95=np.quantile(boot,[.025,.975]).tolist())
            row["gate"] = min(row["arms"]["collision"].values())>=.9
            row["second_accuracy_best_permutation"] = {
                arm: res["second_accuracy_best_permutation"] for arm,res in raw["arms"].items()
            }
            fits.append(row)
        summary[split] = dict(fits=fits,counterexample=entangled_code(split))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(analyze(args.directory),indent=2)+"\n")
