"""Audit one completed physical four-plus-four replication from CPU receipts."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..conditional_paths.checks import require
from ..conditional_paths.report import read, sha

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE/"evidence"
MANIFEST = HERE.parent/"replication/packages/diverse1.txt"
PREVIOUS = HERE.parent/"native_comparison/evidence/jobs/9723358"
PREVIOUS_SHA = "1bc26a636cb319c7ba2274f517cee38d275186ab9e4643e5703ca00494084be7"
SEEDS, READERS = (17, 53), (17, 53, 79, 107)
METHODS = ("mixed", "two", "split", "joint")
METRICS = ("strict", "shortest", "exact")
N, BATCH, REPS = 8192, 16, 16
DRAWS, RNG = 20000, 27611
SEALED = {"energy", "scores", "choices"}
FIELDS = SEALED | {"first", *METRICS}
RECEIPT = {"job", "seed", "root", "readers", "n", "batch", "table", "fit", "fit_sha", "ema",
           "solver_sha", "scorer", "code", "timing", "audit", "seconds", "peak_bytes",
           "methods", "clocks", "decisions_sha", "grids_sha"}


def select(first, energy, scores):
    """Retain the lowest energy copy in each group, then the best reader score."""
    same = first[..., :, None] == first[..., None, :]
    lane = np.arange(8)
    other_better = ((energy[..., :, None] > energy[..., None, :])
                    | ((energy[..., :, None] == energy[..., None, :]) & (lane[:, None] > lane)))
    keep = ~(same & other_better).any(-1)
    return np.where(keep[:, :, None], scores, -np.inf).argmax(-1)


def validate(a, n=N):
    require(set(a) == FIELDS and n > 0 and n % BATCH == 0, "incomplete panels")
    base = (n, len(METHODS))
    specs = {"energy": (base+(8,), np.float32), "first": (base+(8,), np.uint8),
             "scores": (base+(len(READERS), 8), np.float32),
             "choices": (base+(len(READERS),), np.uint8)}
    specs.update({k: (base+(8,), bool) for k in METRICS})
    for k, (shape, dtype) in specs.items():
        require(a[k].shape == shape and a[k].dtype == dtype and np.isfinite(a[k]).all(),
                "invalid array "+k)
    first = a["first"]
    require((first <= np.arange(8)).all() and (first[:, :3, 4:] >= 4).all()
            and np.array_equal(np.take_along_axis(first, first, -1), first), "duplicate identity or scope")
    for key in METRICS:
        require(np.array_equal(a[key], np.take_along_axis(a[key], first, -1)),
                "inconsistent duplicate outcomes")
    require(not (a["exact"] & ~a["strict"]).any() and not (a["strict"] & ~a["shortest"]).any(),
            "inconsistent success flags")
    # All three split deployments share exactly the same four anchor grids.
    # Joint packing may have different numerics even when the noise agrees.
    for key in ("first", "energy", "scores", *METRICS):
        require((a[key][:, :3, ..., :4] == a[key][:, :1, ..., :4]).all(),
                "changed anchor "+key)
    require(np.array_equal(select(first, a["energy"], a["scores"]), a["choices"]),
            "wrong sealed reader choice")


def rates(hit):
    require(hit.ndim == 3 and hit.shape[0] == 2 and hit.shape[2] in (1, 4)
            and hit.dtype == bool, "outcome dimensions")
    return dict(pct=float(100*hit.mean()), successes=int(hit.sum()), trials=int(hit.size),
                by_anchor_pct=(100*hit.mean((1, 2))).tolist(),
                by_anchor_counts=hit.sum((1, 2)).tolist(),
                by_reader_pct=None if hit.shape[2] == 1 else (100*hit.mean((0, 1))).tolist())


def contrast(x, y, level=.95):
    """Resample whole 16-layout batches with every reader and anchor kept together."""
    require(x.shape == y.shape and x.ndim == 3 and x.dtype == y.dtype == bool
            and x.shape[0] == 2 and x.shape[2] in (1, 4) and x.shape[1] > 0
            and x.shape[1] % BATCH == 0 and level in (.95, .975), "unpaired panel outcomes")
    d = x.astype(np.int8)-y
    by_layout = d.sum((0, 2))
    blocks = by_layout.reshape(-1, BATCH).sum(1)
    # Exact empirical bootstrap via the histogram of signed batch totals.
    values, counts = np.unique(blocks, return_counts=True)
    lo = hi = None
    if len(values) > 1:
        weights = np.random.default_rng(RNG).multinomial(len(blocks), counts/len(blocks), size=DRAWS)
        replicates = 100*(weights @ values)/d.size
        tail = .025 if level == .95 else .0125
        lo, hi = map(float, np.quantile(replicates, (tail, 1-tail)))
    return dict(change_pp=float(100*d.mean()), low_pp=lo, high_pp=hi, interval_pct=100*level,
                by_anchor_pp=(100*d.mean((1, 2))).tolist(),
                by_reader_pp=None if d.shape[2] == 1 else (100*d.mean((0, 1))).tolist(),
                trials=int(d.size), gains=int((d > 0).sum()), losses=int((d < 0).sum()),
                gains_by_anchor=(d > 0).sum((1, 2)).tolist(), losses_by_anchor=(d < 0).sum((1, 2)).tolist(),
                layouts_net_positive=int((by_layout > 0).sum()), layouts_net_negative=int((by_layout < 0).sum()))


def compare(x, y, level):
    hit, ref = x["selected"], y["selected"]
    available, old = x["available"], y["available"]
    require(not ((hit & ~available) | (ref & ~old)).any(), "unavailable return")
    gain, loss = hit & ~ref, ref & ~hit
    selected = contrast(hit, ref, level)
    coverage = contrast(available, old)
    details = dict(gains_from_new_coverage=int((gain & ~old).sum()),
                   losses_from_lost_coverage=int((loss & ~available).sum()),
                   gains_when_both_available=int((gain & old).sum()),
                   losses_when_both_available=int((loss & available).sum()))
    require(selected["gains"] == details["gains_from_new_coverage"]+details["gains_when_both_available"]
            and selected["losses"] == details["losses_from_lost_coverage"]+details["losses_when_both_available"],
            "unaccounted switches")
    return dict(selected=selected, available=coverage, **details)


def metric(panels, key):
    flags = np.stack([panels[s][key] for s in SEEDS])
    choices = np.stack([panels[s]["choices"] for s in SEEDS])
    selected = np.take_along_axis(flags, choices, axis=3)
    reached = flags.any(3, keepdims=True)
    rows, outcomes = {}, {}
    for j, method in enumerate(METHODS):
        hit, avail = selected[:, :, j], reached[:, :, j]
        outcomes[method] = dict(selected=hit, available=avail)
        first = flags[:, :, j, :4].any(2)
        second = flags[:, :, j, 4:].any(2)
        mixed = avail & ~flags[:, :, j].all(2, keepdims=True)
        missed = avail & ~hit
        mixed_total = int(mixed.sum()*hit.shape[2])
        correct = int((mixed & hit).sum())
        rows[method] = dict(selected=rates(hit), available=rates(avail),
                            no_answer_panels=int((~avail).sum()),
                            no_answer_decisions=int(np.broadcast_to(~avail, hit.shape).sum()),
                            missed_available=int(missed.sum()),
                            missed_available_by_anchor_reader=missed.sum(1).tolist(),
                            mixed_panels=int(mixed.sum()), mixed_decisions=mixed_total,
                            mixed_successes=correct, mixed_pct=100*correct/mixed_total if mixed_total else None,
                            first_half_only=int((first & ~second).sum()),
                            second_half_only=int((second & ~first).sum()), both_halves=int((first & second).sum()))
    differences = {}
    for ref in METHODS[1:]:
        level = .975 if key == "strict" and ref in ("split", "joint") else .95
        differences["mixed-"+ref] = compare(outcomes["mixed"], outcomes[ref], level)
    return dict(rates=rows, contrasts=differences)


def positive(row):
    return bool(row["low_pp"] is not None and row["high_pp"] is not None
                and 0 < row["low_pp"] < row["high_pp"] and min(row["by_anchor_pp"]) > 0)


def analyze(panels, n=N):
    require(set(panels) == set(SEEDS), "incomplete anchor pair")
    for a in panels.values():
        validate(a, n)
    metrics = {k: metric(panels, k) for k in METRICS}
    strict = metrics["strict"]["contrasts"]
    primary = strict["mixed-two"]["selected"]
    passed = positive(primary)
    secondaries = {k: bool(passed and positive(strict[k]["selected"])) for k in ("mixed-split", "mixed-joint")}
    return dict(layouts=n, batches=n//BATCH, anchors=list(SEEDS), readers=list(READERS), methods=list(METHODS),
                primary=primary, primary_pass=passed, secondary_eligible=passed,
                secondary_pass=secondaries, metrics=metrics)


def timing(stats):
    """Paired timing blocks within one anchor, including total and incremental memory."""
    require(set(stats) == set(METHODS), "missing timing control")
    rows, values = {}, []
    for method in METHODS:
        t = np.asarray(stats[method]["seconds"], float)
        extra = np.asarray(stats[method]["extra_bytes"])
        peak = np.asarray(stats[method]["peak_bytes"])
        require(t.shape == extra.shape == peak.shape == (REPS,) and np.isfinite(t).all() and (t > 0).all()
                and peak.dtype.kind in "iu" and extra.dtype.kind in "iu"
                and (peak >= extra).all() and (extra > 0).all(), "invalid timing or peak memory")
        values.append(t)
        rows[method] = dict(ms_per_layout=float(t.mean()*1000/BATCH),
                            layouts_per_second=float(BATCH/t.mean()), sd_batch_ms=float(t.std(ddof=1)*1000),
                            peak_extra_bytes=int(extra.max()), peak_bytes=int(peak.max()))
    w = np.random.default_rng(RNG).multinomial(REPS, np.full(REPS, 1./REPS), size=DRAWS)
    totals = np.einsum("ab,bc->ac", w, np.stack(values, axis=1), optimize=False)
    ratios = {}
    for j, ref in enumerate(METHODS[1:], 1):
        lo, hi = np.quantile(totals[:, j]/totals[:, 0], (.025, .975))
        ratios["mixed_vs_"+ref] = dict(speedup=float(values[j].mean()/values[0].mean()),
                                      low=float(lo), high=float(hi))
    return dict(standalone=rows, speedup=ratios)


def ledger(root):
    """Include failed reservations and reject missing, pending or duplicate jobs."""
    with (root/"allocation.psv").open(newline="") as src:
        entries = list(csv.DictReader(src, delimiter="|"))
    raw = {e["JobIDRaw"]: e for e in entries}
    require(len(entries) == len(raw), "duplicate accounting job")
    total, completed, failed = 0, [], []
    for line in (root/"jobs.txt").read_text().splitlines():
        if not line.strip():
            continue
        job, tag, minutes, task = line.split()
        require(job.isdecimal() and job in raw and tag == "diverse1"
                and minutes == "150" and task == "evaluate", "unknown request")
        row = raw.pop(job)
        seconds = int(row["ElapsedRaw"])
        require(row["JobName"] == "ph-diverse" and row["TimelimitRaw"] == minutes
                and 0 <= seconds <= 9060, "job identity or duration")
        total += seconds
        state = row["State"].split()[0].rstrip("+")
        if state in ("FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY",
                     "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED", "SPECIAL_EXIT"):
            failed.append(dict(job=job, state=state, seconds=seconds, exit_code=row["ExitCode"]))
        else:
            require(state == "COMPLETED" and row["ExitCode"] == "0:0" and seconds > 0
                    and "gres/gpu=1" in row["AllocTRES"].split(","), "unverified completion")
            completed.append((job, seconds))
    require(not raw and len(completed) == 1, "missing or duplicate successful job")
    job, seconds = completed[0]
    return dict(job=job, seconds=seconds, failed=failed, total_gpu_seconds=total)


def frozen():
    """Recover original identities from immutable pre-scoring signatures only."""
    seals = PREVIOUS/"seals.json"
    require(sha(seals) == PREVIOUS_SHA, "changed native2 signatures")
    records = {}
    for key, digest in read(seals).items():
        file = PREVIOUS/key/"sealed.json"
        require(sha(file) == digest, "changed native2 receipt")
        records[key] = read(file)
    base = records["17"]
    fields = ("fit", "fit_sha", "ema", "scorer", "readers", "code")
    require(base["readers"] == list(READERS)
            and all(obj[k] == base[k] for obj in records.values() for k in fields)
            and records["released17"]["solver_sha"] == records["released53"]["solver_sha"],
            "inconsistent original weights or code")
    old = {k: base[k] for k in fields}
    old["solvers"] = {name: obj["solver_sha"] for name, obj in records.items()}
    return old


def source_digests(original):
    """Check current source and staged manifest against the frozen dependencies."""
    from ..native_comparison.stage import sources as prior_sources
    inherited = {name: path for name, path in prior_sources().items()
                 if path.parent.name != "native_comparison" and name != "value.json"}
    mapping = {name: sha(path) for name, path in inherited.items()}
    require(all(original[k] == v for k, v in mapping.items()), "changed frozen dependency")
    for name in ("diversity.py", "engine.py", "queue.sh", "diverse.slurm", "PLAN.md"):
        mapping[name] = sha(HERE/name)
    mapping["fresh.json"] = sha(EVIDENCE/"fresh.json")
    require(mapping["fresh.json"] == "e7b495dba3615b851667c657c8f70398e8f2501eb747ec63d72b0a9b7e479f5e",
            "changed fresh cohort")
    manifest = "".join(f"{digest}  {name}\n" for name, digest in sorted(mapping.items()))
    require(MANIFEST.read_bytes() == manifest.encode(), "staged source or protocol changed")
    return mapping


def check_drift(a, info):
    """Bound the recorded joint versus split grid changes using observable outcomes."""
    lanes, answers = info["changed_lanes"], info["changed_answers"]
    split, joint = METHODS.index("split"), METHODS.index("joint")
    n = len(a["choices"])
    changed = np.logical_or.reduce([a[k][:, split] != a[k][:, joint] for k in METRICS])
    picks = a["choices"]
    winners = [np.take_along_axis(a[k], picks, -1) for k in METRICS]
    changed_hits = np.logical_or.reduce([z[:, split] != z[:, joint] for z in winners])
    changed_indices = int((picks[:, split] != picks[:, joint]).sum())
    require(type(lanes) is int and type(answers) is int and changed.sum() <= lanes <= 8*n
            and changed_hits.sum() <= answers <= min(n*len(READERS), changed_indices+lanes*len(READERS)),
            "inconsistent packing drift")
    return dict(changed_lanes=lanes, changed_answers=answers, changed_indices=changed_indices,
                lanes_with_changed_flags=int(changed.sum()), answers_with_changed_flags=int(changed_hits.sum()))


def arrays(path, info):
    for name in ("selections", "decisions"):
        require(sha(path/(name+".npz")) == info[name+"_sha"], "changed "+name)
    with np.load(path/"selections.npz", allow_pickle=False) as g:
        require(set(g.files) == FIELDS and len(g.files) == len(FIELDS), "post-grade schema")
        data = dict(g)
    with np.load(path/"decisions.npz", allow_pickle=False) as p:
        require(set(p.files) == SEALED and len(p.files) == len(SEALED), "pre-grade schema")
        for key in SEALED:
            v = p[key]
            require(v.dtype == data[key].dtype and v.shape == data[key].shape
                    and v.tobytes() == data[key].tobytes(), "graded decisions differ from sealed ones")
    validate(data, N)
    return data


def preflight(audit, draw):
    require(audit["seed"] == draw and audit["successful"] is True
            and isinstance(audit["engine"], dict), "failed development checks")
    engine = audit["engine"]
    require(engine["draw"] == draw and engine["canonical"] is True and engine["noise_calls"] == 54
            and engine["initial_lanes"] == [[0, 1, 4, 5], [2, 3, 6, 7]]
            and engine["standalone"] == 16 and engine["joint"] is True, "failed canonical replay")
    for field, cap in (("changed_grids", 128), ("changed_choices", 64), ("changed_answers", 64)):
        require(type(engine[field]) is int and 0 <= engine[field] <= cap, "impossible preflight changes")
    require(engine["changed_answers"] <= engine["changed_choices"]+len(READERS)*engine["changed_grids"]
            and all(np.isfinite(engine[k]) and engine[k] >= 0 for k in ("max_energy_delta", "max_score_delta")),
            "inconsistent preflight deltas")


def load(path, job, seed, original, code, table):
    sealed = read(path/"sealed.json")
    info = read(path/"score.json")
    require(set(sealed) == RECEIPT and set(info) == RECEIPT | {"selections_sha", "changed_lanes", "changed_answers"}
            and all(info[k] == v for k, v in sealed.items()), "post-seal change")
    stream = 171000000 + 1000000*seed
    other = next(s for s in SEEDS if s != seed)
    model = original["solvers"]
    solvers = dict(anchor=model[str(seed)], release=model["released17"], other=model[str(other)])
    require((info["job"], info["seed"], info["root"], info["solver_sha"]) == (job, seed, stream, solvers)
            and all(info[k] == original[k] for k in ("fit", "fit_sha", "ema", "scorer", "readers")),
            "wrong solver, stream or reader")
    require(info["table"] == table and info["code"] == code and info["methods"] == list(METHODS)
            and (info["n"], info["batch"], info["clocks"]) == (N, BATCH, [42]), "wrong evaluation protocol")
    preflight(info["audit"], stream+100000)
    require(info["timing"] == read(path/"timing.json") and 0 < info["seconds"] <= 9002
            and info["peak_bytes"] > 0, "execution timing")
    require(len(info["grids_sha"]) == 64 and len(bytes.fromhex(info["grids_sha"])) == 32,
            "invalid private grid digest")
    if (path/"private.npz").exists():
        require(sha(path/"private.npz") == info["grids_sha"], "changed private grids")
    data = arrays(path, info)
    fields = ("seed", "root", "solver_sha", "seconds", "peak_bytes", "audit",
              "decisions_sha", "grids_sha", "selections_sha")
    details = {k: info[k] for k in fields}
    details.update(timing=timing(info["timing"]), packing=check_drift(data, info),
                   timed_seconds=sum(sum(x["seconds"]) for x in info["timing"].values()),
                   score_sha=sha(path/"score.json"))
    return data, details


def report(root=EVIDENCE):
    root = Path(root)
    accounting = ledger(root)
    job = accounting["job"]
    top = root/"jobs"/job
    original = frozen()
    code = source_digests(original["code"])
    table = read(EVIDENCE/"fresh.json")["test"]["sha256"]
    require((top/"code.txt").read_bytes() == MANIFEST.read_bytes(), "unregistered job source")
    if (top/"actual.slurm").exists():
        require(sha(top/"actual.slurm") == code["diverse.slurm"], "changed launch script")
    env = read(top/"environment.json")
    require("GH200" in env["gpu"] and env["seed"] == 461179, "wrong execution environment")
    require(read(top/"seals.json") == {str(s): sha(top/str(s)/"sealed.json") for s in SEEDS},
            "missing or changed anchor seals")
    panels, deployments = {}, {}
    for seed in SEEDS:
        panels[seed], deployments[str(seed)] = load(top/str(seed), job, seed, original, code, table)
    require(sum(v["seconds"]+v["timed_seconds"] for v in deployments.values()) <= accounting["seconds"]+2,
            "runtime exceeds allocation")
    return dict(**analyze(panels, N), accounting=accounting, deployments=deployments,
                manifest_sha=sha(MANIFEST), seals_sha=sha(top/"seals.json"), table_sha=table,
                fit=original["fit"], fit_sha=original["fit_sha"], ema=original["ema"],
                scorer=original["scorer"], code=code,
                bootstrap=dict(replicates=DRAWS, seed=RNG, block=BATCH), notes=[
                    "Each comparison keeps all anchors and reader deployments together in the original batches.",
                    "Intervals concern new layouts conditional on these weights and random streams. Readers and shared checkpoints give dependent observations.",
                    "The primary contrast is mixed minus two in returned strict success. It requires a positive 95% lower limit and positive effects by both anchors.",
                    "Only after primary success can either secondary pass. Each requires a positive lower two-sided 97.5% limit and positive effects by both anchors.",
                    "Other intervals are descriptive. Null limits indicate no observed batch variation. Effects are percentage points.",
                    "Availability counts anchor-layout panels once. Returned answers, gains and losses count four dependent deployments per panel.",
                    "Mixed panels contain at least one successful and one failed candidate under the stated metric.",
                    "The CPU audit reconstructs choices from energies, reader scores and duplicate identities. Scoring and joint versus split grid differences use the sealed job's records.",
                    "Timing compares matched development batches within each anchor. Speedup divides control time by mixed time.",
                    "Milliseconds per layout measure batch throughput. Peak memory and incremental peak memory are bytes."
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(report(args.evidence), sort_keys=True, indent=2, allow_nan=False)+"\n")
