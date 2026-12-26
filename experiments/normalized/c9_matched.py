"""Descriptive cross-draw comparisons on the signed-off C9 grade archive.

No model calls. Eligibility, solver seed and maze are fixed before contrasting
two solvers on the same four starts in a different draw. Use from the repo
root with python -m experiments.normalized.c9_matched <grade directory>.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import c9_recovery as source

SEED, REPLICATES = 261226, 50000
POLICIES = ("original", "next", "previous")


def control_digest(flags, local):
    """Fingerprint public control grades and local picks in C11 axis order."""
    digest = hashlib.sha256()
    for array in (flags, local):
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def read_local(folder):
    # read_grades already authenticated each archive and the deployment.
    run = json.loads((Path(__file__).parent / "evidence/c9_results.json").read_text())
    records = {(r["name"], r["repeat"]): r for r in run["deployment"]["records"]}
    rows = []
    for seed in source.audit.SEEDS:
        for draw in range(3):
            idx = [records[seed, draw]["policies"].index(p) for p in POLICIES]
            with np.load(folder / f"grade-{seed}-{draw}.npz", allow_pickle=False) as data:
                row = data["choices"][:, idx, 0].T
                source.require(row.dtype == np.uint8 and row.shape == (3, 1000) and row.max() < 8)
                source.require(np.array_equal(row, data["picks"][:, idx, 0].T))
                rows.append(row)
    return np.stack(rows, axis=1).reshape(3, 3, 3, 1000)


def interval(delta, total, replicates):
    """Bootstrap paired risk differences, retaining all occurrences of a layout."""
    # Group layouts by identical sufficient statistics, including ineligible ones.
    values, freq = np.unique(np.stack((delta, total), axis=1), axis=0, return_counts=True)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(total), freq / len(total), size=replicates)
    sample = np.einsum("ij,jk->ik", weights, values)
    defined = sample[:, 1] > 0
    use = sample[defined]
    ci = None
    if len(use) and np.ptp(use[:, 0] / use[:, 1]):
        ci = np.percentile(100 * use[:, 0] / use[:, 1], [2.5, 97.5]).round(4).tolist()
    return dict(paired_pp_95=ci, undefined_resamples=int((~defined).sum()))


def compare(weight, success, replicates):
    """weight[s,r,m] counts eligible screens for target draw r of maze m."""
    weight = weight.astype(np.int64)
    same, other = success[..., :1], success[..., 1:]
    wins = (other & ~same).sum(-1) * weight
    losses = (same & ~other).sum(-1) * weight
    den = 2 * weight.sum(axis=(0, 1))
    delta = (wins - losses).sum(axis=(0, 1))
    n = int(den.sum())
    counts = (weight[..., None] * success).sum((0, 1))
    return dict(mazes=int((den > 0).sum()), screens_with_target=n // 2, comparisons=n,
                same=int(counts[:, 0].sum()), partners=int(counts[:, 1:].sum()),
                gains=int(wins.sum()), losses=int(losses.sum()),
                net_pp=round(100 * int(delta.sum()) / n, 4) if n else None,
                by_seed=[dict(comparisons=int(2 * w.sum()), same=int((w * s[..., 0]).sum()),
                              next=int((w * s[..., 1]).sum()), previous=int((w * s[..., 2]).sum()))
                         for w, s in zip(weight, success)],
                **interval(delta, den, replicates))


def panel_analysis(native, available, replicates):
    """Fixed-fit estimates of the two analytic envelopes and the paired excess.

    Native attempts must be iid conditional on (layout, solver). Each maze
    contributes 3 solver fits x 3 draws x 2 partner directions. Use BOTH
    orientations of every unordered pair against each homogeneous fit.
    """
    s, r, n = native.shape[:3]
    if s != 3:
        raise ValueError("the panel assumes exactly three solver fits")
    found = available.astype(np.int64)
    gain = (found[..., 1:].sum(-1) - 2 * found[..., 0]).sum((0, 1))
    den = np.full(n, 2 * s * r)
    miss = ~available[..., 0]
    recovered = (miss & ~miss.all(axis=1, keepdims=True)).sum((0, 1))
    discordant = (native[..., :4].any(-1) ^ native[..., 4:].any(-1)).sum((0, 1))

    def estimate(total):
        return dict(estimate_pp=round(100 * total.sum() / den.sum(), 4),
                    **interval(total, den, replicates))

    def envelope(bound):
        return dict(upper_envelope=estimate(bound), mixed_minus_envelope=estimate(gain - bound))

    pairs = []
    for i, seed in enumerate(source.audit.SEEDS):
        j = (i + 1) % s
        pooled = (found[i, ..., 1] + found[j, ..., 2]).sum(0)
        pairs.append(dict(seeds=[int(seed), int(source.audit.SEEDS[j])],
                          mixed=int(pooled.sum()), total=2*r*n,
                          homogeneous=[int(found[k, ..., 0].sum()) for k in (i, j)]))
    return dict(pairs=pairs, discordant_native_halves=int(discordant.sum()),
                native_miss_with_another_draw_hit=int(recovered.sum()),
                preserve_four=envelope(discordant),
                preserve_one=envelope(2 * recovered / (1 - (7/8)**16)))


def describe(strict, replicates=REPLICATES):
    # solver, draw, layout, policy, slot
    if (strict.dtype != np.bool_ or strict.ndim != 5 or strict.shape[:2] != (3, 3)
            or strict.shape[-2:] != (3, 8)
            or not np.array_equal(strict[..., :4], np.broadcast_to(
                strict[..., :1, :4], strict[..., :4].shape))):
        raise ValueError("expected three draws and identical protected slots")
    lost = ~strict[..., 0, :].any(-1)
    left, right = np.roll(lost, 1, axis=1), np.roll(lost, -1, axis=1)
    trials = strict[..., 4:].any(-1)
    guard_miss = ~strict[..., 0, :4].any(-1)
    stable = guard_miss.all(axis=1, keepdims=True)
    available = strict.any(-1)
    one = compare(left.astype(int) + right, trials, replicates)
    two = compare(left & right, trials, replicates)
    full = compare(np.ones_like(lost), available, replicates)
    strata = {}
    for key, mask in (("always_missed", stable), ("sometimes_missed", ~stable)):
        region = guard_miss & mask
        additions = (region[..., None] & trials).sum(axis=(0, 1, 2))
        strata[key] = dict(guard_misses=int(region.sum()), native_misses=int((region & lost).sum()),
                           same=int(additions[0]), partners=int(additions[1:].sum()),
                           net=int(additions[1:].sum() - 2 * additions[0]))
    return dict(native_misses=int(lost.sum()), one_screen=one, two_screens=two,
                all_eight_vs_mixed=full, first_four=strata,
                panel=panel_analysis(strict[..., 0, :], available, replicates))


def report(folder):
    flags = source.read_grades(folder)
    local = read_local(folder)
    digest = control_digest(flags.transpose(3, 0, 1, 2, 4, 5), local)
    return dict(job=source.audit.JOB, receipts=source.audit.RECEIPTS,
                metric="strict", exploratory=True, seeds=list(map(int, source.audit.SEEDS)),
                bootstrap=dict(unit="maze", seed=SEED, replicates=REPLICATES),
                controls_sha256=digest, **describe(flags[..., 1]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    print(json.dumps(report(cli.parse_args().folder), indent=2, allow_nan=False))
