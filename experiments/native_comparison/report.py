"""Reproduce the fixed-cohort EBR comparison from compact CPU-only receipts.

All comparisons retain the original layout batches, including both solver
streams and every reader fit. Stored live allocation is never reconstructed
from the full-depth counterfactual.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from ..conditional_paths.checks import require
from ..conditional_paths.report import read, sha
from ..live_budget.report import BATCH, FIT, METRICS, N, READER_SEEDS, RECEIPT, SCORER, SOLVERS
from ..marginal_value import report as value
from ..prefix_memory.metrics import paired


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE/"evidence"
PREVIOUS = "9707276"
NATIVE2_SHA = "c7f20d307d8e17316722fe884688c4ac67c277f9061cdac579d53bbedc4697ee"
REFERENCE_SHA = {
    17: "13abb734288b300ed4c744234849c08e878b370c43e54ac5ec049980d224e620",
    53: "9e025941a8401bef3e36c1c97eefb92d6b002e56d64362d9ace5b02a1022d762",
}
SEEDS = tuple(REFERENCE_SHA)
TEST = "92db265f3cae4edfa0a431a35ff0efe8875aad52ff02cb0cb70c821e91076af6"


def reference():
    """Re-audit the immutable, already reported choices before any comparison."""
    fresh = value.EVIDENCE/"fresh.json"
    require(sha(fresh) == "fd455990c8a1fb1727ced9931191c11ffae4bb88161a8149e2780a0bde5cf42a"
            and read(fresh)["test"]["sha256"] == value.TABLE == TEST, "wrong historical panel")
    requests, _, _ = value.jobs(value.EVIDENCE)
    arrays, meta = {}, {}
    for seed, expected in REFERENCE_SHA.items():
        job, seconds = requests[seed]
        path = value.EVIDENCE/"jobs"/job/str(seed)/job
        require(job == PREVIOUS and sha(path/"score.json") == expected, "changed historical receipt")
        a, rec, _ = value.load(value.EVIDENCE, seed, job, seconds, value.code())
        arrays[seed], meta[seed] = a, rec
    require(value.METHODS == ("short", "full", "gain", "risk", "reader", "energy")
            and (value.N, value.BATCH, value.REPS) == (8192, 16, 24), "wrong historical protocol")
    for j, count in enumerate((64054, 64635, 64631, 64625, 64590, 64538)):
        require(sum(int(a["strict"][:, j].sum()) for a in arrays.values()) == count,
                "reference total differs from reported result")
    return arrays, meta


def summary(x):
    """Solver draw, layout, independent reader deployment (singleton for energy)."""
    require(x.ndim == 3 and x.dtype == bool and x.shape[2] in (1, len(READER_SEEDS)), "shape")
    return dict(pct=float(100*x.mean()), successes=int(x.sum()), decisions=int(x.size),
                by_stream=x.sum(1).tolist(), stream_pct=(100*x.mean((1, 2))).tolist(),
                reader_pct=(100*x.mean((0, 1))).tolist() if x.shape[2] > 1 else None)


def contrast(x, y):
    """A fixed energy selector repeats across readers only in a mixed contrast."""
    require(x.ndim == y.ndim == 3 and x.shape[:2] == y.shape[:2] and x.shape[1] > 0
            and x.shape[1] % BATCH == 0 and x.dtype == y.dtype == bool
            and x.shape[2] in (1, 4) and y.shape[2] in (1, 4), "unpaired panel outcomes")
    a, b = np.broadcast_arrays(x, y)
    def blocks(z):
        return z.transpose(0, 2, 1).reshape(len(z)*z.shape[2], -1, BATCH).mean(2)
    estimates = paired(blocks(a), blocks(b), seed=27611)
    d = a.astype(float)-b
    return dict(change_pp=float(estimates["change_pp"]),
                low_pp=None if estimates["low_pp"] is None else float(estimates["low_pp"]),
                high_pp=None if estimates["high_pp"] is None else float(estimates["high_pp"]),
                stream_pp=(100*d.mean((1, 2))).tolist(),
                reader_pp=(100*d.mean((0, 1))).tolist() if d.shape[2] > 1 else None,
                decisions=int(d.size), gains=int((d > 0).sum()), losses=int((d < 0).sum()),
                gains_by_stream=(d > 0).sum(1).tolist(), losses_by_stream=(d < 0).sum(1).tolist(),
                layouts_gained=int((d.sum((0, 2)) > 0).sum()),
                layouts_lost=int((d.sum((0, 2)) < 0).sum()))


def representatives(first, energy):
    """Lowest-energy copy of each grid, earliest clock then lane on ties."""
    require(first.shape == energy.shape and len(first.shape) == 2, "duplicate inputs")
    t = np.arange(energy.shape[1])
    same = first[:, :, None] == first[:, None, :]
    lower = (energy[:, :, None] > energy[:, None, :]) | (
        (energy[:, :, None] == energy[:, None, :]) & (t[:, None] > t[None, :]))
    return ~(same & lower).any(2)


def choice(scores, first, energy):
    """Reconstruct maximum learned score among the representatives."""
    keep = representatives(first, energy)
    require(scores.shape == (*first.shape, 4) and np.isfinite(scores).all(), "wrong reader scores")
    return np.where(keep[..., None], scores, -np.inf).argmax(1)


FAMILIES = ("released", "continued")
CLOCKS = (42, 84, 168)
READERS = ("short", "full")
NATIVE = ("first42", "first84", "first168", "energy42", "energy84", "terminal", "archive")
TIMED = ("energy42", "terminal", "archive", "full")
REPS = 24
SEALED = {"e", "early_score", "full_score", "choice", "native"}
POOLS = {"early": slice(0, 8), "middle": slice(8, 16), "terminal": slice(16, 24),
         "archive": slice(0, 24)}
POOL_FOR = {"energy42": "early", "energy84": "middle", "terminal": "terminal",
            "archive": "archive", "short": "early", "full": "archive"}
WORK = {"first42": 42, "first84": 84, "first168": 168, "energy42": 336,
        "energy84": 672, "terminal": 1344, "archive": 1344, "short": 336, "full": 1344,
        "gain": 651, "risk": 651}


def winners(energy):
    """Global indices. Terminal inspects 16:24 only, archive inspects all 24."""
    fixed = np.broadcast_to(np.array([0, 8, 16]), (len(energy), 3))
    phases = [energy[:, sl].argmin(1)+sl.start for sl in POOLS.values()]
    return np.column_stack((fixed, *phases)).astype(np.uint8)


def validate(a, n=N):
    require(set(a) == SEALED | set(METRICS) | {"first"} and n > 0 and n % BATCH == 0,
            "incomplete panel or decision bank")
    specs = {"e": ((n, 24), np.float32), "first": ((n, 24), np.int16),
             "early_score": ((n, 4, 8), np.float32), "full_score": ((n, 4, 24), np.float32),
             "choice": ((n, 2, 4), np.uint8), "native": ((n, len(NATIVE)), np.uint8)}
    specs.update({k: ((n, 24), bool) for k in METRICS})
    for k, (dims, dtype) in specs.items():
        require(a[k].shape == dims and a[k].dtype == dtype and np.isfinite(a[k]).all(),
                "invalid array "+k)
    first, energy = a["first"], a["e"]
    require((first >= 0).all() and (first <= np.arange(24)).all()
            and np.array_equal(first, np.take_along_axis(first, first, 1)), "duplicate map")
    for key in METRICS:
        require(np.array_equal(a[key], np.take_along_axis(a[key], first, 1)),
                "inconsistent duplicate hits")
    require(not (a["exact"] & ~a["strict"]).any() and not (a["strict"] & ~a["shortest"]).any(),
            "inconsistent scoring")
    require(np.array_equal(a["native"], winners(energy)), "wrong native choice or clock")
    for j, (field, width) in enumerate((("early_score", 8), ("full_score", 24))):
        pick = choice(a[field].transpose(0, 2, 1), first[:, :width], energy[:, :width])
        require(np.array_equal(pick, a["choice"][:, j]), "wrong reader choice "+field)


def parity(a, historical):
    """The continued replay must reproduce all old deployed short and full returns."""
    require(np.array_equal(a["choice"], historical["choice"][:, :2]), "old reader indices changed")
    for k in METRICS:
        for i in range(2):
            selected = np.take_along_axis(a[k], a["choice"][:, i], 1)
            require(np.array_equal(selected, historical[k][:, i]), "old "+k+" selections changed")
    fields = historical["features"]
    winner = a["choice"][:, 0]
    scores = np.take_along_axis(a["early_score"], winner[..., None], 2).squeeze(2)
    require(np.array_equal(scores, fields[:, :, 0]) and
            np.array_equal(np.take_along_axis(a["e"], winner, 1), fields[:, :, 2]) and
            (a["e"][:, :8].min(1)[:, None] == fields[:, :, 3]).all(), "old score or energy changed")


def selected(a, metric):
    flags = a[metric]
    y = {name: np.take_along_axis(flags, a["native"][:, i:i+1], 1)
         for i, name in enumerate(NATIVE)}
    y.update({name: np.take_along_axis(flags, a["choice"][:, i], 1)
              for i, name in enumerate(READERS)})
    available = {name: flags[:, sl].any(axis=1, keepdims=True) for name, sl in POOLS.items()}
    return y, available


def family(data, key):
    rows = [selected(data[s], key) for s in SEEDS]
    selected_by_name, available = ({k: np.stack([r[i][k] for r in rows]) for k in rows[0][i]}
                                   for i in (0, 1))
    pairs = (("full", "archive"), ("full", "terminal"), ("archive", "terminal"),
             ("short", "energy42"), ("short", "archive"), ("full", "short"),
             ("terminal", "energy42"), ("archive", "energy42"), ("terminal", "energy84"),
             ("terminal", "first168"), ("energy42", "first42"))
    def delta(m, n):
        return contrast(selected_by_name[m], selected_by_name[n])
    result = dict(rates={m: summary(x) for m, x in selected_by_name.items()},
                  availability={m: summary(x) for m, x in available.items()},
                  contrasts={m+"-"+n: delta(m, n) for m, n in pairs},
                  availability_change=contrast(available["archive"], available["terminal"]))
    # The following are panel counts for fixed energy, deployment counts for a reader.
    detail = {}
    for method, pool in POOL_FOR.items():
        reached, hit = available[pool], selected_by_name[method]
        require(not (hit & ~reached).any(), "selected an unavailable answer")
        misses = ~hit & reached
        detail[method] = dict(missed_available=int(misses.sum()),
                              no_answer=int(np.broadcast_to(~reached, hit.shape).sum()),
                              missed_available_by_stream=misses.sum(1).tolist())
    result["misses"] = detail
    gains = {}
    for method in ("archive", "full"):
        won = selected_by_name[method] & ~selected_by_name["terminal"]
        earlier_only = ~available["terminal"]
        gains[method] = dict(over_terminal=int(won.sum()),
                             no_correct_terminal=int((won & earlier_only).sum()),
                             terminal_solution_also_present=int((won & ~earlier_only).sum()))
    result["source_of_gains"] = gains
    return selected_by_name, result


def compare(data, historical, key):
    """Bridge the old live result to new static controls without oracle substitution."""
    release, continued = (family(data[f], key) for f in FAMILIES)
    base, replay = release[0], continued[0]
    adaptive = {m: np.stack([historical[s][key][:, value.METHODS.index(m)] for s in SEEDS])
                for m in ("gain", "risk")}
    static = {m: contrast(replay[m], base[m]) for m in (*NATIVE, *READERS)}
    gap = {method+"-"+f+"_"+name: contrast(adaptive[method], estimates[name])
           for method in adaptive for f, estimates in (("released", base), ("continued", replay))
           for name in ("energy42", "terminal", "archive", "short", "full")}
    bridge = [static["terminal"], continued[1]["contrasts"]["archive-terminal"],
              continued[1]["contrasts"]["full-archive"], gap["gain-continued_full"]]
    require(np.isclose(sum(row["change_pp"] for row in bridge), gap["gain-released_terminal"]["change_pp"],
                       rtol=0., atol=1e-10), "inconsistent attribution")
    return dict(released=release[1], continued=continued[1], continued_minus_released=static,
                historical={m: summary(y) for m, y in adaptive.items()}, historical_minus_replay=gap,
                bridge_pp=dict(zip(("solver", "archive", "reader", "allocation"),
                                  (row["change_pp"] for row in bridge), strict=True)))


def clocks(data):
    def histogram(indices):
        return np.bincount((indices//8).ravel(), minlength=3).tolist()
    result = {}
    for family_name in FAMILIES:
        entries = [data[family_name][s] for s in SEEDS]
        result[family_name] = dict(archive_energy=[histogram(a["native"][:, NATIVE.index("archive")])
                                                   for a in entries],
                                   full_reader=[histogram(a["choice"][:, 1]) for a in entries],
                                   early_full_score_max_shift=[float(np.abs(a["early_score"]-
                                       a["full_score"][:, :, :8]).max()) for a in entries])
    return result


def timing(stats):
    """Synchronized standalone measurements. Never combine unrelated jobs as pairs."""
    require(set(stats) == set(TIMED), "missing timing control")
    records, values = {}, {}
    for key in TIMED:
        t = np.asarray(stats[key]["seconds"], float)
        peak = np.asarray(stats[key]["extra_bytes"])
        require(t.shape == peak.shape == (REPS,) and np.isfinite(t).all() and (t > 0).all()
                and peak.dtype.kind in "iu" and (peak > 0).all(), "invalid timing or peak memory")
        values[key] = t
        records[key] = dict(ms_per_layout=float(t.mean()*1000/BATCH),
                            layouts_per_second=float(BATCH/t.mean()),
                            sd_batch_ms=float(t.std(ddof=1)*1000),
                            peak_extra_bytes=int(peak.max()))
    w = np.random.default_rng(27611).multinomial(REPS, np.full(REPS, 1./REPS), size=20000)
    totals = np.einsum("ab,bc->ac", w, np.stack(list(values.values()), 1), optimize=False)
    require(np.isfinite(totals).all() and (totals > 0).all(), "bad timing resamples")
    ratios = {}
    for name, ref in (("full", "archive"), ("archive", "terminal"), ("full", "terminal"),
                      ("energy42", "terminal")):
        d = totals[:, TIMED.index(ref)]/totals[:, TIMED.index(name)]
        lo, hi = np.quantile(d, (.025, .975))
        ratios[name+"_vs_"+ref] = dict(speedup=float(values[ref].mean()/values[name].mean()),
                                       low=float(lo), high=float(hi))
    return dict(standalone=records, speedup=ratios)


def ledger(folder):
    with (folder/"allocation.psv").open(newline="") as src:
        entries = list(csv.DictReader(src, delimiter="|"))
    raw = {e["JobIDRaw"]: e for e in entries}
    require(len(raw) == len(entries), "duplicate accounting job")
    complete, failed, total = {}, [], 0
    for line in (folder/"jobs.txt").read_text().splitlines():
        if not line.strip():
            continue
        job, _, minutes, stage = line.split()
        require(stage == "native" and job.isdecimal() and job in raw, "unknown request")
        row = raw.pop(job)
        elapsed = int(row["ElapsedRaw"])
        require(row["JobName"] == "ph-native" and int(minutes) == int(row["TimelimitRaw"]) == 240
                and 0 <= elapsed <= 240*60+60, "wrong execution or duration")
        total += elapsed
        if row["State"].split()[0].rstrip("+") in ("FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL",
                                                  "OUT_OF_MEMORY", "PREEMPTED", "BOOT_FAIL"):
            failed.append(dict(job=job, state=row["State"], seconds=elapsed))
            continue
        require(row["State"] == "COMPLETED" and row["ExitCode"] == "0:0" and elapsed > 0
                and "gres/gpu=1" in row["AllocTRES"].split(","), "unverified execution")
        complete[job] = elapsed
    require(not raw and len(complete) == 1, "need a single complete replay and full accounting")
    job, = complete
    return dict(job=job, seconds=complete[job], total_gpu_seconds=total, failed=failed)


def raw_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def verify_match(proof, seed, a, historical, prior):
    parity(a, historical)
    require(proof["matched"] is True and proof["checked"] == N*2*len(READER_SEEDS)
            and proof["job"] == PREVIOUS and proof["receipt_sha"] == REFERENCE_SHA[seed]
            and all(proof[k] == prior[k] for k in ("groups_sha", "selections_sha", "grids_sha"))
            and proof["choice_sha"] == raw_sha(a["choice"]) == raw_sha(historical["choice"][:, :2])
            and len(proof["selected_sha"]) == 64 and len(bytes.fromhex(proof["selected_sha"])) == 32,
            "old returns failed parity")


def source_digests():
    from .stage import sources
    staged = sources()
    require({"confidence.py", "CONFIDENCE.md", "native.py", "native.slurm", "README.md"} <= set(staged),
            "missing native2 source or protocol")
    mapping = {name: sha(path) for name, path in staged.items()}
    manifest = "".join(f"{digest}  {name}\n" for name, digest in sorted(mapping.items()))
    require(hashlib.sha256(manifest.encode()).hexdigest() == NATIVE2_SHA, "native2 source manifest changed")
    return mapping


# Supplement only. The original methods and their score/choice arrays stay
# untouched, including the 42-step reader evaluated in its own call.
CONTROLS = ("mean", "logmean", "weakest", "entropy", "mode", "medoid", "consensus")
WINDOWS = ("early", "middle", "terminal", "archive")
ENERGY_FOR = ("energy42", "energy84", "terminal", "archive")


def decoder_pick(scores):
    """Max score, then max mean confidence, then earliest local index."""
    top = scores == scores.max(2, keepdims=True)
    return np.where(top, scores[:, :1], -np.inf).argmax(2)


def confidence_window(records, window):
    return records["pooled" if window == "archive" else "ranks"][:, :, POOLS[window]]


def validate_confidence(records, a):
    """Audit the secondary decisions separately from the pre-existing methods."""
    n = len(a["first"])
    require(set(records) == {"ranks", "pooled", "choice"}, "missing confidence arrays")
    for field in ("ranks", "pooled"):
        z = records[field]
        require(z.shape == (n, len(CONTROLS), 24) and z.dtype == np.float64 and np.isfinite(z).all(),
                "invalid confidence summaries "+field)
    winners = records["choice"]
    require(winners.shape == (n, len(WINDOWS), len(CONTROLS)) and winners.dtype == np.uint8
            and np.array_equal(records["ranks"][:, :4].view(np.uint64),
                               records["pooled"][:, :4].view(np.uint64)),
            "local decoder statistics changed under pooling")
    tol = 1.e-9
    for j, name in enumerate(WINDOWS):
        sl = POOLS[name]
        ids = a["first"][:, sl]
        length = ids.shape[1]
        q = confidence_window(records, name)
        mu, logmean, weakest, entropy, mode, medoid, consensus = q.transpose(1, 0, 2)
        require((weakest >= 1/6-tol).all() and (mu <= 1.+tol).all() and (weakest <= mu+tol).all()
                and (logmean >= -np.log(6)-tol).all() and (logmean <= tol).all()
                and (weakest <= np.exp(logmean)+tol).all() and (np.exp(logmean) <= mu+tol).all()
                and (entropy >= -np.log(6)-tol).all() and (entropy <= logmean+tol).all(),
                "impossible probability or entropy")
        require((consensus >= -np.log(6*length)-tol).all() and (consensus <= tol).all(),
                "invalid mixture log probability")
        same = ids[:, :, None] == ids[:, None, :]
        require(np.array_equal(mode, same.sum(2)), "grid frequency differs from duplicate groups")
        # Each nonidentical pair contributes 1..900 to each endpoint, counting
        # each unordered pair twice. Equal grids also share the same mixture.
        require(np.equal(medoid, np.rint(medoid)).all()
                and (-medoid >= length-mode).all() and (-medoid <= 900*(length-mode)).all()
                and (medoid.sum(1) % 2 == 0).all(), "impossible medoid distances")
        first_local = same.argmax(2)
        require(np.array_equal(medoid, np.take_along_axis(medoid, first_local, 1))
                and np.allclose(consensus, np.take_along_axis(consensus, first_local, 1),
                                atol=tol, rtol=0.), "duplicates have conflicting fixed scores")
        require(np.array_equal(decoder_pick(q)+sl.start, winners[:, j]),
                "wrong confidence winner or tie break "+name)
    require((records["pooled"][:, 5] <= records["ranks"][:, 5]).all(),
            "Hamming distance decreased after adding candidates")


def confidence_indices(a, records, name):
    """Local identity comparisons must never drop an off-clock first copy."""
    i, sl = WINDOWS.index(name), POOLS[name]
    if name in ("early", "archive"):
        learn = a["choice"][:, 0 if name == "early" else 1]
    else:
        # The reader is pointwise. Clock tags and candidate scores come from
        # the sealed 24-wide call. Restrict its representative mask afresh.
        learn = choice(a["full_score"][:, :, sl].transpose(0, 2, 1), a["first"][:, sl],
                       a["e"][:, sl])+sl.start
    fixed = {m: records["choice"][:, i, j:j+1] for j, m in enumerate(CONTROLS)}
    j = NATIVE.index(ENERGY_FOR[i])
    return dict(energy=a["native"][:, j:j+1], reader=learn, **fixed)


def confidence_ties(a, records, name):
    """Count ambiguities between distinct grids, excluding duplicate-only ties."""
    scores = confidence_window(records, name)
    tied = scores == scores.max(2, keepdims=True)
    sl = POOLS[name]
    ids = a["first"][:, sl]
    earliest = np.take_along_axis(ids, tied.argmax(2), 1)
    final = np.take_along_axis(a["first"], records["choice"][:, WINDOWS.index(name)], 1)
    undecided = (tied & (ids[:, None] != earliest[..., None])).any(2)
    return dict(top_score_tied=(tied.sum(2) > 1).sum(0), different_grids_tied=undecided.sum(0),
                mean_tiebreak_changed_grid=(earliest != final).sum(0))


def mixed_rates(mixed, hit):
    """Report only panels where selection can affect this specific metric."""
    use = np.broadcast_to(mixed, hit.shape)
    actual = (hit & use).sum()
    return dict(decisions=int(use.sum()), successes=int(actual),
                pct=float(100*actual/use.sum()) if use.any() else None,
                by_stream=(hit & use).sum(1).tolist())


def confidence_summary(panels, records):
    result = {}
    for family_name in FAMILIES:
        result[family_name] = {}
        for name in WINDOWS:
            indices, ties = [], []
            for s in SEEDS:
                a, z = panels[family_name][s], records[family_name][s]
                indices.append(confidence_indices(a, z, name))
                ties.append(confidence_ties(a, z, name))
            row = {"ties": {k: np.stack([t[k] for t in ties]).tolist() for k in ties[0]}}
            for key in METRICS:
                y = np.stack([panels[family_name][s][key] for s in SEEDS])
                eligible = y[:, :, POOLS[name]]
                possible = eligible.any(2, keepdims=True)
                mixed = possible & ~eligible.all(2, keepdims=True)
                def choose(m):
                    return np.take_along_axis(y, np.stack([a[m] for a in indices]), axis=2)
                hit = {m: choose(m) for m in indices[0]}
                require(all(not (v & ~possible).any() for v in hit.values()), "off-clock selection")
                row[key] = dict(available=summary(possible),
                                rates={m: summary(v) for m, v in hit.items()},
                                mixed_panels=int(mixed.sum()), mixed_by_stream=mixed.sum((1, 2)).tolist(),
                                mixed_rates={m: mixed_rates(mixed, v) for m, v in hit.items()},
                                missed_available={m: int((possible & ~v).sum()) for m, v in hit.items()},
                                reader_minus={m: contrast(hit["reader"], hit[m]) for m in ("energy", *CONTROLS)},
                                fixed_minus_energy={m: contrast(hit[m], hit["energy"]) for m in CONTROLS})
            result[family_name][name] = row
    return dict(**result, controls=CONTROLS, windows=WINDOWS, notes=[
        "Secondary analyses use the same intact panels. No confidence result changes a primary choice or test.",
        "The probability summaries and mixture use initially blank cells. Mode and medoid use complete grids.",
        "The largest raw score wins, then highest mean confidence, then earliest eligible candidate.",
        "At steps 84 and 168 the individual reader is restricted retrospectively to that clock, with local deduplication.",
        "The early and archive readers are the original separately executed policies. No supplementary latency claim is made.",
        "Mixed panels contain both a successful and a failed candidate for the stated metric. Reader rates count four deployments.",
        "Tie counts have rows by stream and columns by control. Different-grid ties exclude repeated copies alone.",
        "Reader-minus-control effects use the same eligible candidates and 512-batch resampling as the main analysis."
    ])


def load_confidence(path, main, a):
    meta = read(path/"confidence.json")
    require(all(meta[k] == main[k] for k in ("job", "seed", "root", "clocks", "table", "grids_sha",
                                             "selections_sha", "code", "n", "batch"))
            and meta["controls"] == list(CONTROLS), "confidence provenance differs from main")
    require(meta["confidence_sha"] == sha(path/"confidence.npz"), "changed confidence records")
    with np.load(path/"confidence.npz", allow_pickle=False) as rec:
        records = dict(rec)
    validate_confidence(records, a)
    return records, meta["confidence_sha"]


def load(folder, record, family_name, seed, source, historical, prior):
    released = family_name == "released"
    solver = "released" if released else seed
    key = f"released{seed}" if released else str(seed)
    job = record["job"]
    path = folder/"jobs"/job/key
    env = read(path/"environment.json")
    require("GH200" in env["gpu"] and env["seed"] == 451687, "startup or device")
    obj = read(path/"score.json")
    require((obj["job"], obj["seed"], obj["root"], obj["solver_sha"]) ==
            (job, solver, value.ROOTS[seed], SOLVERS[solver][1]), "identity or draw mismatch")
    require((obj["fit"], obj["fit_sha"], obj["ema"], obj["readers"]) ==
            (FIT, RECEIPT, prior["ema"], list(READER_SEEDS)), "reader provenance")
    require(obj["table"] == TEST and obj["code"] == source and obj["scorer"] == SCORER,
            "wrong layout table, code or scorer")
    require((obj["n"], obj["batch"], obj["clocks"], obj["methods"], obj["native"]) ==
            (N, BATCH, list(CLOCKS), list(READERS), list(NATIVE)), "wrong deployment order")
    audit = read(path/"audit.json")
    require(obj["audit"] == audit and audit["seed"] == value.ROOTS[seed]+100000
            and audit["native"] is True and audit["terminal"] is True
            and audit["observer"] is True and audit["stablemax"] is True
            and audit["standalone"] == list(TIMED) and audit["full_choices"] == 4, "failed preflight")
    require(obj["timing"] == read(path/"timing.json") and 0 < obj["seconds"] <= record["seconds"]+2
            and obj["peak_bytes"] > 0, "execution timing")
    seal = read(path/"sealed.json")
    require(seal == {k: v for k, v in obj.items() if k not in ("groups_sha", "parity")},
            "post-seal change")
    for file, field in (("selections", "selections_sha"), ("groups", "groups_sha"), ("private", "grids_sha")):
        f = path/(file+".npz")
        require(len(obj[field]) == 64 and len(bytes.fromhex(obj[field])) == 32, "invalid artifact receipt")
        if file != "private" or f.exists():
            require(sha(f) == obj[field], "changed "+file)
    with np.load(path/"groups.npz", allow_pickle=False) as g:
        data = dict(g)
    with np.load(path/"selections.npz", allow_pickle=False) as f:
        require(set(f.files) == SEALED and all(np.array_equal(f[k], data[k]) for k in SEALED),
                "scored choices differ from committed choices")
    validate(data)
    if released:
        require(obj["parity"] is None, "release has no historical return")
    else:
        verify_match(obj["parity"], seed, data, historical, prior)
    info = dict(key=key, root=obj["root"], solver_sha=obj["solver_sha"],
                seconds=obj["seconds"], peak_bytes=obj["peak_bytes"], parity=obj["parity"],
                selections_sha=obj["selections_sha"], groups_sha=obj["groups_sha"],
                timing=timing(obj["timing"]))
    controls, info["confidence_sha"] = load_confidence(path, obj, data)
    return data, info, controls


def report(folder=EVIDENCE):
    previous, meta = reference()
    record = ledger(folder)
    source = source_digests()
    root = folder/"jobs"/record["job"]
    keys = [str(s) for s in SEEDS]+[f"released{s}" for s in SEEDS]
    require(read(root/"seals.json") == {k: sha(root/k/"sealed.json") for k in keys},
            "four-way pre-scoring seal mismatch")
    require(read(root/"confidence_seals.json") == {k: sha(root/k/"confidence.json") for k in keys},
            "four-way confidence seal mismatch")
    panels, jobs, controls = {}, {}, {}
    for f in FAMILIES:
        panels[f], jobs[f], controls[f] = {}, {}, {}
        for seed in SEEDS:
            panels[f][seed], jobs[f][str(seed)], controls[f][seed] = load(
                folder, record, f, seed, source, previous[seed], meta[seed])
    require(sum(job["seconds"] for group in jobs.values() for job in group.values()) <= record["seconds"]+2,
            "collection duration exceeds allocation")
    metrics = {k: compare(panels, previous, k) for k in METRICS}
    supplement = confidence_summary(panels, controls)
    for f in FAMILIES:
        for key in METRICS:
            for m, k in (("early", "short-energy42"), ("archive", "full-archive")):
                require(supplement[f][m][key]["reader_minus"]["energy"] == metrics[key][f]["contrasts"][k],
                        "supplement changed a main comparison")
    old_timing = {str(s): {m: value.timing(meta[s]["timing"])[m] for m in ("short", "full", "gain", "risk")}
                  for s in SEEDS}
    return dict(metrics=metrics, confidence=supplement,
                clocks=clocks(panels), deployments=jobs, accounting=record,
                layouts=N, batch=BATCH, batches=N//BATCH, test_sha=TEST, prior_job=PREVIOUS,
                code=source, manifest_sha=NATIVE2_SHA, main_seal_sha=sha(root/"seals.json"),
                confidence_seal_sha=sha(root/"confidence_seals.json"),
                streams=[value.ROOTS[s] for s in SEEDS], readers=READER_SEEDS, descents=WORK,
                historical_timing=old_timing, notes=[
                    "Descriptive replay on previously scored generated Maze layouts. It is not a new held-out or official benchmark.",
                    "One released solver runs both streams. Each continued solver runs its matched stream. Each pair uses common draws.",
                    "Energy-only rates count solver-stream and layout pairs. Reader rates cross those pairs with four separate deployments.",
                    "Reader contrasts repeat an energy answer across readers when needed. The repeated cases are dependent.",
                    "Intervals resample 512 complete layout batches jointly over all deployments, 20,000 times at fixed fits and draws.",
                    "Null bounds indicate no observed variation. Gains and losses count decisions. Layout counts use the net deployment sign.",
                    "Terminal selects minimum energy among eight step-168 endpoints. Archive selects among all 24 at steps 42, 84 and 168.",
                    "The eight-start replay differs from the earlier five-start 336-step reference protocol.",
                    "Full ranks those same 24 grids with a frozen individual reader. Short ranks only the eight step-42 grids.",
                    "Historical gain and risk use their recorded live compact results. Prior energy priority used a reader to select its return.",
                    "The additive bridge follows one comparison order on percentage means. It is not a causal or order-independent decomposition.",
                    "Reported first-lane policies are retrospective. Descent counts are single-lane equivalents and omit selection cost.",
                    "Timing measures separate complete policies on development batches. Speedup divides reference time by method time.",
                    "Historical timings come from a different job. The replay makes no paired speed claim across jobs.",
                    "Returned-grid equality was checked on Isambard. Offline checks use the sealed hashes, indices, early scores and all outcome flags."
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    args = parser.parse_args()
    result = report(args.evidence)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False, sort_keys=True)+"\n")
    for name in FAMILIES:
        current = result["metrics"]["strict"][name]
        print(name, {k: round(row["pct"], 4) for k, row in current["rates"].items()})
    print("gain to released terminal bridge", result["metrics"]["strict"]["bridge_pp"])
