"""What if only one maze in a batch could continue? Offline, full-size draws only."""
import argparse
import json

import numpy as np

from ..live_budget.report import BATCH, EXTEND, contrast
from ..marginal_value import report as first
from . import report as second


def ranks(priority):
    """Lower ranks continue first. The first occurrence wins a tie."""
    if priority.ndim != 4 or priority.shape[1] % BATCH or not np.isfinite(priority).all():
        raise ValueError("expected solver by layout by policy by reader")
    scores = priority.reshape(len(priority), -1, BATCH, *priority.shape[2:])
    order = np.argsort(-scores, axis=2, kind="stable")
    return np.argsort(order, axis=2).reshape(priority.shape)


def analyze(early, full, priority, route):
    shape = (2, early.shape[1], 4)
    if (early.shape != shape or full.shape != shape or early.dtype != bool or full.dtype != bool
            or priority.shape != (*shape[:2], 2, shape[2]) or route.shape != priority.shape):
        raise ValueError("missing paired deployments")
    rank = ranks(priority)
    if not np.array_equal(rank < EXTEND, route):
        raise ValueError("priority did not reconstruct the live five slots")
    changes = full.astype(np.int8) - early
    counts = (changes > 0).reshape(2, -1, BATCH, 4).sum(axis=2)
    result = dict(base_pct=100*float(early.mean()), full_pct=100*float(full.mean()),
                  recoveries_per_batch=np.bincount(counts.ravel(), minlength=BATCH+1).tolist(),
                  possible_recoveries=int((changes > 0).sum()), possible_harms=int((changes < 0).sum()),
                  layouts=shape[1], paired_batches=shape[1]//BATCH, slots={})
    for k in range(BATCH+1):
        chosen = rank < k
        gain, risk = (np.where(chosen[:, :, i], full, early) for i in range(2))
        def record(y):
            return dict(strict_pct=100*float(y.mean()), rescued=int((y & ~early).sum()),
                        harmed=int((~y & early).sum()))
        row = dict(descents=336+63*k, gain=record(gain), risk=record(risk),
                   shared=int(chosen.all(axis=2).sum()), oracle_rescues=int(np.minimum(counts, k).sum()))
        if k in (1, 2, EXTEND):
            row.update(gain_minus_risk=contrast(gain, risk), gain_minus_full=contrast(gain, full))
        result["slots"][str(k)] = row
    return result


def report(replicate):
    source = second if replicate else first
    selected, _, _ = (second.ledger if replicate else first.jobs)(source.EVIDENCE)
    data = [source.load(source.EVIDENCE, s, *selected[s], source.code())[0] for s in (17, 53)]
    strict = np.stack([(d["selected"] if replicate else d)["strict"] for d in data])
    out = analyze(strict[:, :, 0], strict[:, :, 1], np.stack([d["priority"][:, :2] for d in data]),
                  np.stack([d["route"][:, :2] for d in data]))
    return dict(study="frontier" if replicate else "discovery", **out,
                note="Early vs full-size endings only. No compact replay, actual time or new training.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replicate", action="store_true")
    args = p.parse_args()
    folder = (second if args.replicate else first).EVIDENCE
    (folder/"slots.json").write_text(json.dumps(report(args.replicate), indent=2, allow_nan=False)+"\n")
