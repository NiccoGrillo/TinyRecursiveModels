"""Descriptive private-versus-extra-search comparison on audited CPU receipts.

No change to the original primary test. See PRIVATE.md for the decision history.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import report as locked

SHARED = (*locked.WIDTH, *locked.SITES)
PACKED = tuple("packed_"+k for k in locked.WIDTH[1:])
RIVALS = SHARED + PACKED


def fair_counts(n, end):
    """Integer binomial coefficients through end, inclusive."""
    value = 1
    for j in range(min(n, end)+1):
        yield value
        value = value*(n-j)//(j+1)


def tail(ones, twos, observed):
    """Enumerate both tails for independent random signs of weights 1 and 2."""
    n = ones+twos
    if n == 0:
        return None
    if observed == 0:
        return dict(p=1., log10_p=0.)
    # For W = Binom(ones,.5) + 2 Binom(twos,.5), the signed sum is
    # 2W - ones - 2*twos. Use integer counts, doubling only disjoint tails.
    stop = (ones+2*twos-abs(observed))//2
    prefix = []
    total = 0
    for c in fair_counts(ones, stop):
        total += c
        prefix.append(total)
    outcomes = 2*sum(c*prefix[min(ones, stop-2*j)]
                     for j, c in enumerate(fair_counts(twos, stop//2)))
    locked.require(0 < outcomes <= 1 << n, "invalid signed tail")
    prob = outcomes/(1 << n)
    logp = math.log10(prob) if prob else math.log10(outcomes)-n*math.log10(2)
    return dict(p=prob if prob else None, log10_p=logp)


def change(x, y, mask=None):
    """One sign per layout, even when both fit differences are nonzero."""
    locked.require(x.shape[0] == len(locked.SEEDS), "expected two fits")
    row = locked.compare(x, y, mask)
    d = x.astype(int)-y
    if mask is not None:
        d *= mask
    total = d.sum(0)
    neg2, neg1, ties, pos1, pos2 = np.bincount(total+2, minlength=5).tolist()
    plus, minus = pos1+pos2, neg1+neg2
    cancelled = int(((total == 0) & (d != 0).any(0)).sum())
    row.update(layouts_by_signed_sum=[neg2, neg1, ties, pos1, pos2],
               opposite_fits=cancelled,
               sign=tail(plus+minus, 0, plus-minus),
               sign_flip=tail(pos1+neg1, pos2+neg2, int(total.sum())))
    return row


def indicators(panel, method, label):
    """Width padding aliases the first grid. Keep only the real columns."""
    packed = method.startswith("packed_")
    name = method.removeprefix("packed_")
    j = locked.WIDTH[1:].index(name) if packed else locked.INDEX[name]
    k = int(name[5:]) if name in locked.WIDTH else 12
    hits = panel[label][:, :, j, :k]
    pick = panel["choice"][:, :, j]
    chosen = np.take_along_axis(hits, pick[..., None], axis=2).squeeze(2)
    available = hits.any(2)
    return dict(selected=chosen, available=available, overlooked=available & ~chosen)


def comparison(private, other, mask=None):
    selected = change(private["selected"], other["selected"], mask)
    available = change(private["available"], other["available"], mask)
    avoided = change(other["overlooked"], private["overlooked"], mask)
    if selected["n"]:
        locked.require(np.isclose(selected["change_pp"], available["change_pp"]+avoided["change_pp"]),
                       "selection accounting")
    return dict(selected=selected, available=available, fewer_overlooked=avoided)


def counts(mask):
    return dict(total=int(mask.sum()), by_seed=mask.sum(1).tolist(),
                distinct_layouts=int(mask.any(0).sum()))


def coverage(values, data):
    """Count rescues on the *original* all-eight failures, before and after ranking."""
    failed = ~values["width8"]["available"]
    private = values["private"]
    have = private["available"] & failed
    returned = private["selected"] & failed
    union = np.logical_or.reduce([values[k]["available"] for k in locked.SITES])
    def overlap(other):
        available = other & failed
        return dict(both=counts(have & available), private_only=counts(have & ~available),
                    site_only=counts(available & ~have), neither=counts(failed & ~have & ~available),
                    returned_by_private_without_retained_site_success=counts(returned & ~available))
    by_site = {k: overlap(values[k]["available"]) for k in locked.SITES}
    j = locked.INDEX["private"]
    pick = data["choice"][:, :, j]
    winners = returned[..., None] & (pick[..., None] == np.arange(8, 12))
    locked.require(np.array_equal(winners.any(2), returned), "wrong private rescue slot")
    multi = (winners & (data["edits"][:, :, j] > 1)).any(2)
    outside = (winners & (data["absent"][:, :, j] > 0)).any(2)
    return dict(failed=counts(failed), private_available=counts(have),
                private_returned=counts(returned), private_overlooked=counts(have & ~returned),
                multi_edit_returns=counts(multi), outside_first_four_returns=counts(outside),
                multi_edit_returns_without_retained_site_success=counts(multi & ~union),
                by_retained_site_method=by_site, retained_site_union=overlap(union),
                private_minus_on_failed={k: comparison(private, values[k], failed) for k in SHARED})


def timing(raw):
    """Timings are paired by resident development batch within a solver."""
    audit = locked.timing(raw)
    table = raw["timing"]
    n = locked.REPS
    draws = np.random.default_rng(27611).multinomial(n, np.full(n, 1/n), size=20000)
    own = np.asarray(table["private"]["seconds"], float)*1000/locked.EVAL_BATCH
    baseline = np.einsum("ab,b->a", draws, own, optimize=False)/n
    def interval(point, values):
        low, high = np.quantile(values, [.025, .975])
        return dict(mean=float(point), low=float(low), high=float(high))
    result = {}
    for method in RIVALS:
        name = method.removeprefix("packed_")
        if method in PACKED:
            impl, vector = "nested", raw["ordinary_timing"]["nested"][name]
        else:
            impl, vector = audit["implementation"].get(name, "standalone"), table[name]
        ref = np.asarray(vector["seconds"], float)*1000/locked.EVAL_BATCH
        paired = np.einsum("ab,b->a", draws, ref, optimize=False)/n
        result[method] = dict(implementation=impl, proxy=name in locked.WIDTH[1:] and method in SHARED,
                              cost=locked.clock_summary(vector),
                              private_minus_ms=interval(own.mean()-ref.mean(), baseline-paired),
                              private_speedup=interval(ref.mean()/own.mean(), paired/baseline))
    return dict(private=audit["standalone"]["private"], rivals=result)


def analyze(arrays, drift, clocks):
    locked.require(len(arrays) == len(drift) == len(clocks) == len(locked.SEEDS), "incomplete fits")
    def stack(items, keys):
        return {k: np.stack([q[k] for q in items]) for k in keys}
    keys = (*locked.LABELS, "choice")
    data = stack(arrays, (*keys, "edits", "absent"))
    simultaneous = stack(drift, keys)
    metrics = {}
    for label in locked.LABELS:
        values = {k: indicators(simultaneous if k in PACKED else data, k, label)
                  for k in ("private", *RIVALS)}
        metrics[label] = dict(
            rates={k: {item: locked.rates(value) for item, value in v.items()} for k,v in values.items()},
            private_minus={k: comparison(values["private"], values[k]) for k in RIVALS})
        if label == "strict":
            metrics[label]["empty_eight"] = coverage(values, data)
    return dict(metrics=metrics, timing_by_seed={str(seed): timing(raw)
                  for seed,raw in zip(locked.SEEDS, clocks, strict=True)})


def report(root=locked.EVIDENCE):
    """Require the original complete audit and recheck all joined receipts."""
    full = locked.report(root)
    training = full["training"]
    evaluation = root/"eval"
    records, _ = locked.ledger(evaluation, scoring=True)
    arrays, drift, clocks, fit_cost = [], [], [], {}
    for seed, job, times in zip(locked.SEEDS, full["jobs"], full["timing"], strict=True):
        jid = job["job"]
        panels, stats, details, packed = locked.evaluation_job(evaluation, records[jid], training)
        locked.require(job["seed"] == seed and job == details and stats == times, "changed receipts")
        path = evaluation/"jobs"/jid
        if not path.exists():
            path = evaluation/"jobs"/str(seed)/jid
        raw = locked.read(path/"timing.json")
        locked.require(locked.timing(raw) == times, "changed timing")
        arrays.append(panels)
        drift.append(packed)
        clocks.append(raw)
        fit = training["fits"][str(seed)]["private"]["job"]
        fit_cost[str(seed)] = training["accounting"]["completed_seconds"][fit]
    result = analyze(arrays, drift, clocks)
    for label, study in result["metrics"].items():
        for name in ("private", *SHARED):
            row = full["metrics"][label]["rates"][name]
            for field in ("selected", "available"):
                locked.require(study["rates"][name][field] == row[field], "primary rate drift")
        for name in locked.WIDTH[1:]:
            row = full["packing_sensitivity"][name][label]
            for field in ("selected", "available"):
                locked.require(study["rates"]["packed_"+name][field] == row["simultaneous_"+field],
                               "packed rate drift")
    return dict(**result, solvers=locked.SEEDS, layouts=full["layouts"], test_sha=full["test_sha"],
                jobs=full["jobs"], private_fit_gpu_seconds=fit_cost,
                sources={name: locked.sha(locked.HERE/name)
                         for name in ("PRIVATE.md", "report.py", "private_comparison.py", "EVALUATION.md")},
                notes=[
                    "Exploratory contrasts chosen after early development results. No decision rules.",
                    "Rates and deltas use percentages and points respectively. Fewer overlooked is rival minus private.",
                    "Signed layout histogram bins are -2, -1, 0, 1, 2 after summing the two fits.",
                    "Pointwise 95% intervals resample complete layouts 20,000 times at fixed fits. No multiplicity correction.",
                    "Exact two-sided signs exclude ties. Sign flips preserve magnitudes. Null sign records mean no discordance.",
                    "Empty-eight counts use the original eight. Only retained drafts enter site coverage, never all tested edits.",
                    "Width timing proxies use the faster whole vector. Packed rows use shared-draw simultaneous timings.",
                    "Timing comparisons resample 12 paired development blocks per solver. Private speedup above one favors private.",
                    "Fit time excludes training common solvers and readers, building caches and auditing. See the campaign ledger."
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, default=locked.EVIDENCE)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.evidence.resolve()) and args.out.name != "private_comparison.json":
        parser.error("Use private_comparison.json inside evidence to keep the original reports intact.")
    output = report(args.evidence)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False, sort_keys=True)+"\n")
    for name, summary in output["metrics"]["strict"]["private_minus"].items():
        row = summary["selected"]
        print(name, "private minus rival", row["change_pp"], [row["low_pp"], row["high_pp"]])
