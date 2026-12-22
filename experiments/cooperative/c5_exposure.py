"""Replay C5 training exposure from two private validity masks, without solver calls.

python -B -m experiments.cooperative.c5_exposure valid.npz snapshot.json --out report.json
The two arrays valid0 and valid1 retain the frozen bank's original row order.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import c5_objective as objective


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized_share(miss, other, arm):
    """Mean over updates of the within-batch coefficient mass on seven misses."""
    weight = objective.weights(dict(miss=miss, other_miss=other), arm).double()
    require((weight > 0).all() and (weight == weight.round()).all(), "expected integer weights")
    pairs = torch.stack(((weight * miss).sum(1), weight.sum(1)), 1).long()
    ratios = (Fraction(a, b) for a, b in pairs.tolist())
    return sum(ratios, Fraction()) / len(pairs)


def check_trace(trace, ids, miss, other):
    seen = torch.zeros(sum(objective.GROUPS), dtype=torch.long)
    start = 0
    for row in trace:
        stop = row["step"]
        require(start < stop <= len(ids), "invalid window")
        window = slice(start, stop)
        seen += torch.bincount(ids[window].flatten(), minlength=len(seen))
        expected = dict(updates=stop-start, rows=ids[window].numel(),
                        misses=int(miss[window].sum()),
                        both_miss=int((miss[window] & other[window]).sum()),
                        unique=int((seen > 0).sum()), max_reuse=int(seen.max()))
        require(all(row[k] == v for k, v in expected.items()), f"trace mismatch at update {stop}")
        start = stop
    require(start == len(ids), "incomplete trace")


def replay(valid, snapshot):
    groups = objective.GROUPS
    require(valid.dtype == torch.bool and valid.shape == (2, sum(groups), 7), "invalid masks")
    four = valid[:, :, :4]
    require(torch.equal(four[0], four[1]), "changed original answers")
    hard, mixed, easy = four[0].split(groups)
    require(not hard.any() and mixed.any(1).all() and not mixed.all(1).any() and easy.all(),
            "wrong layout strata")
    failed = ~valid.any(2)
    records = [j for j in snapshot["jobs"] if j["state"] == "COMPLETED"
               and j["arm"] in ("bank", *objective.ARMS)]
    jobs = {j["arm"]: j for j in records}
    require(len(records) == len(jobs) == 4, "expected one bank and three complete fits")
    bank = jobs["bank"]["done"]
    require(bank["groups"] == list(groups) and bank["misses"] == failed.sum(1).tolist()
            and bank["both"] == int(failed.all(0).sum())
            and bank["distinct_misses"] == int(failed.any(0).sum()), "bank mismatch")
    steps, ids, trials, _ = zip(*objective.plan())
    require(steps == tuple(range(1, objective.STEPS+1)), "unexpected plan")
    ids, trials = torch.stack(ids), torch.stack(trials)
    miss, other = failed[trials, ids], failed[1-trials, ids]
    counts = miss.sum(1)
    zero = int((counts == 0).sum())
    fits = {}
    for arm in objective.ARMS:
        fit = jobs[arm]
        done = fit["done"]
        require(done["arm"] == arm and done["job"] == fit["id"] and done["bank"] == bank["job"]
                and done["bank_sha"] == bank["sha256"] and done["step"] == objective.STEPS
                and fit["config"]["batch"] == objective.BATCH, "unmatched training bank or plan")
        check_trace(fit["trace"], ids, miss, other)
        share = normalized_share(miss, other, arm)
        fits[arm] = dict(job=fit["id"], windows_checked=len(fit["trace"]),
                         miss_coefficient_fraction=str(share), miss_coefficient_pct=float(100*share))
    return dict(training_only=True, bank=bank["job"], bank_sha256=bank["sha256"],
                batches=len(ids), visits=ids.numel(), miss_visits=int(miss.sum()),
                both_miss_visits=int((miss & other).sum()), zero_miss_batches=zero,
                zero_miss_pct=100*zero/len(ids), batches_by_miss_count=torch.bincount(counts).tolist(),
                distinct_layouts_seen=ids.unique().numel(), distinct_misses_seen=ids[miss].unique().numel(),
                distinct_misses_in_bank=bank["distinct_misses"], fits=fits,
                definition="A miss means all seven earlier attempts failed on the sampled draw. "
                           "Sum their normalized example weights within each batch, then average "
                           "across updates. These coefficients do not measure gradient magnitudes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("masks", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.masks, allow_pickle=False) as arrays:
        valid = torch.from_numpy(np.stack([arrays[k] for k in ("valid0", "valid1")]))
    result = replay(valid, json.loads(args.snapshot.read_text()))
    result.update(validity_sha256=digest(args.masks), objective_sha256=digest(objective.__file__))
    with args.out.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
