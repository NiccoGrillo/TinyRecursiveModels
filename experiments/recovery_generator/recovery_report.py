"""Reproduce the two-wave experiment using compact receipts only.

With --training-only, report accepted audits and completed training runs,
without reading unfinished runs or opening evaluation outcomes.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from ..paired_generation.pg_report import ratio

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE/"evidence"
CACHE = {17: "9702898", 53: "9702899"}
SEEDS = tuple(CACHE)
ARMS = ("paired", "private", "single")
CHECKS = (250, 1500, 3000, 4500, 6000)
STEPS, RESERVED, HALF, BATCH = 6000, 8192, 8192, 16
METRICS = ("loss", "endpoint", "ramp", "routing", "localization", "entropy", "field_grad",
           "support_fraction", "mean_strength", "parameter_grad")
FIXED = tuple("fixed_"+str(i) for i in range(5))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def digest(text):
    return isinstance(text, str) and len(text) == 64 and len(bytes.fromhex(text)) == 32


def ledger(root, scoring=False):
    """Report all charges. Failed or running IDs never supply outcomes."""
    with (root/"allocation.psv").open(newline="") as src:
        entries = list(csv.DictReader(src, delimiter="|"))
    raw = {e["JobIDRaw"]: e for e in entries}
    require(len(raw) == len(entries), "duplicate accounting job")
    complete, failed, pending = {}, [], []
    total = 0
    for line in (root/"jobs.txt").read_text().splitlines():
        if not line.strip():
            continue
        job, _, minutes, stage, seed, *args = line.split()
        require(job.isdecimal() and job in raw and 0 < int(minutes) <= 540 and int(seed) in CACHE,
                "unknown job, duration or solver")
        row = raw.pop(job)
        seed = int(seed)
        if scoring:
            require(stage == "evaluate" and len(args) == 4 and args[0] in ("first", "last")
                    and all(x.isdecimal() for x in args[1:]), "evaluation request")
        else:
            require(stage in ("audit", "train") and len(args) == (1 if stage == "audit" else 3)
                    and args[0] == CACHE[seed] and (stage == "audit" or
                    (args[1].isdecimal() and args[2] in ARMS)), "training request")
        state = row["State"].split()[0].rstrip("+")
        seconds = int(row["ElapsedRaw"])
        require(int(row["TimelimitRaw"]) == int(minutes) and seconds >= 0, "job limit or elapsed time")
        detail = dict(job=job, stage=stage, seed=seed, args=args, seconds=seconds,
                      state=row["State"], exit_code=row["ExitCode"])
        total += seconds
        if state in ("PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED"):
            pending.append(detail)
        elif state in ("FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY",
                       "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED", "SPECIAL_EXIT"):
            failed.append(detail)
        else:
            require(state == "COMPLETED" and row["ExitCode"] == "0:0" and seconds > 0
                    and "gres/gpu=1" in row["AllocTRES"].split(","), "unverified completion")
            complete[job] = detail
    require(not raw, "unlisted allocation")
    return complete, dict(elapsed_gpu_seconds=total, failed=failed, pending=pending,
                          completed_seconds={k: v["seconds"] for k, v in complete.items()})


def code():
    packages = {"paired_generation": "pg.py pg_cache.py pg_model.py pg_rollout.py",
                "answer_archive": "reader.py budget.py", "history_control": "history.py",
                "conditional_paths": "branches.py feedback.py proposal.py",
                "alternative_descent": "backbone.py", "prefix_memory": "io_utils.py",
                "recovery_generator": "prior.py recovery.py LOCK.md"}
    source = {f: sha(HERE.parent/package/f) for package, files in packages.items() for f in files.split()}
    source.update({"run.slurm": sha(HERE.parent/"replication/recovery.slurm"),
                   "validation.json": sha(HERE.parent/"conditional_paths/evidence/validation.json")})
    return source


def provenance(seed):
    f = HERE.parent/"paired_generation/evidence/jobs"/CACHE[seed]/"done.json"
    cache = read(f)
    refs = read(HERE.parent/"history_control/evidence/jobs/9682669/done.json")
    ref, = [v for v in refs["fits"] if v["arm"] == "private" and v["seed"] == seed]
    frozen = code()
    require(cache["config"]["seed"] == seed and ref["steps"] == 9600
            and all(frozen[k] == v for k, v in cache["config"]["files"].items()), "cache dependency")
    rows = [r for r in cache["files"] if r["split"] == "train" and r["start"] >= 16384+RESERVED]
    dev, = [r for r in cache["files"] if r["split"] == "dev"]
    groups = [sum(r[k] for r in rows) for k in ("none", "mixed")] + [sum(r["stop"]-r["start"] for r in rows)]
    require(groups[2] == 40960, "training range")
    ident = dict(cache=CACHE[seed], cache_sha=sha(f), code=frozen, reader=ref["ema_sha"],
                 source=cache["config"])
    return ident, groups, dev["none"]


def device(root, seed):
    data = read(root/"environment.json")
    require("GH200" in data["gpu"] and data["seed"] == seed, "job environment")


def events(c, n, empty=None):
    """Check all paired switch counts, incl. changes on source failures alone."""
    require(c["layouts"] == n and c["source_empty"] + c["source_available"] == n
            and (empty is None or empty == c["source_empty"])
            and all(type(v) is int and 0 <= v <= 4*n for v in c.values()), "panel denominator")
    for p, total in (("", n), ("failed_", c["source_empty"])):
        def val(key):
            return c[p+key]
        for q in ("", "base_", "oracle_"):
            require(val(q+"selected") <= val(q+"available") <= total, "selected unavailable")
        for key in ("available", "selected"):
            require(max(val(key), val("base_"+key)) <= val("oracle_"+key), "impossible ceiling")
        for suffix, pos, neg in (("available", "added", "lost"), ("selected", "rescued", "harmed")):
            new, old = val(suffix), val("base_"+suffix)
            require(new-old == val(pos)-val(neg) and val(pos) <= min(new, total-old)
                    and val(neg) <= min(old, total-new), "wrong paired counts")
    for k in ("available", "base_available", "oracle_available"):
        require(c[k] == c["source_available"] + c["failed_"+k], "protected source lost")
    for k in ("added", "lost"):
        require(c[k] == c["failed_"+k], "availability changed despite solved source")
    for k in ("selected", "base_selected", "oracle_selected", "rescued", "harmed"):
        require(0 <= c[k]-c["failed_"+k] <= c["source_available"], "bad failure partition")
    require(c["oracle_additions"] == c["oracle_available"]-c["base_available"]
            and c["oracle_rescues"] == c["oracle_selected"]-c["base_selected"]
            and max(c["selected_if_all_a"], c["selected_if_all_b"]) <= c["oracle_selected"]
            and c["identity"]+c["action_a"]+c["action_b"] == 4*n
            and c["active_wins"]+c["active_losses"] <= 4*n-c["identity"], "oracle or action count")


def audit(path, seed):
    device(path, seed)
    d = read(path/"audit.json")
    identity, groups, _ = provenance(seed)
    q = d["replay"]
    require(d["status"] == "pass" and d["identity"] == identity and d["counts"] == groups
            and d["diagnostics"] == 256 and d["parameters"] > 0, "preflight identity")
    require(q["plans"] == 81 and q["reverse"] == 0 and 0 < q["moved"] <= q["support"] <= 16*72
            and all(q[k] > 0 for k in ("action_rms", "left", "right", "private", "displace")),
            "support or donor controls")
    g = d["grads"]
    grads = [*g["fields"], g["write"], g["attention"], g["history"], g["focus"]]
    require(len(grads) == 6 and min(grads) > 0 and np.isfinite(grads).all(), "endpoint gradient")
    require(tuple(v["arm"] for v in d["checks"]) == ARMS*2, "preflight arm coverage")
    for row in d["checks"]:
        events(row["counts"], 4, 4)
        require(row["seconds"] > 0 and all(np.isfinite(row["metrics"][m]) for m in METRICS),
                "preflight metrics")
    return d


def diagnosis(c):
    """A fixed diagnostic. Separate opportunity under extra runs from deployment."""
    failed = c["source_empty"]
    gain = c["failed_added"]
    loss = c["failed_lost"]
    oracle = c["failed_oracle_available"]-c["failed_base_available"]
    return dict(n=c["layouts"], failed=failed,
                selected=c["selected"], available=c["available"], native=c["base_selected"],
                failed_native=c["failed_base_selected"], failed_selected=c["failed_selected"],
                failed_rescued=c["failed_rescued"], failed_harmed=c["failed_harmed"],
                failed_native_available=c["failed_base_available"], failed_available=c["failed_available"],
                failed_oracle_selected=c["failed_oracle_selected"], oracle_additions=oracle,
                added=gain, lost=loss, unrealized_additions=oracle-gain,
                selected_if_all_fields=[c["selected_if_all_a"], c["selected_if_all_b"]],
                identities=c["identity"], distinct_outputs=c["different_fields"])


def fitted(path, request, preflight, audit_sha, dev_empty):
    seed, arm = request["seed"], request["args"][2]
    device(path, seed)
    cfg, done = read(path/"config.json"), read(path/"done.json")
    require((done["arm"], done["seed"], done["steps"], done["config"]) == (arm, seed, STEPS, cfg)
            and cfg["identity"] == preflight["identity"] and cfg["audit"] == request["args"][1]
            and cfg["audit_sha"] == audit_sha and cfg["train_groups"] == preflight["counts"],
            "fit receipt mismatch")
    expected = dict(seed=seed, arm=arm, steps=STEPS, batch=4, ema=.995, warmup=300, peak_lr=.00035,
                    actions=3, parameters=preflight["parameters"], reserved=RESERVED)
    ids = cfg["diagnostic_ids"]
    require(all(cfg[k] == v for k, v in expected.items()) and len(ids) == len(set(ids)) == 256
            and 0 <= min(ids) <= max(ids) < RESERVED and digest(done["schedule_sha"])
            and digest(done["ema_sha"]), "fit configuration")
    if (path/"ema_6000.pt").exists():
        require(sha(path/"ema_6000.pt") == done["ema_sha"], "checkpoint changed")
    logs = [json.loads(v) for v in (path/"train.jsonl").read_text().splitlines()]
    steps = sorted([1, 10, 250, *range(100, STEPS+1, 100)])
    require([row["step"] for row in logs] == steps, "missing training iterations")
    prev, unique, reuse, seconds = 0, 0, 0, 0
    checks = {}
    for row in logs:
        t = row["step"]
        require(row["updates"] == t-prev and row["draws"] == t*4 and unique <= row["unique"] <= t*4
                and reuse <= row["max_reuse"] <= t*4 and row["seconds"] >= seconds
                and row["native_forward"] == t*16*(6+3*36)
                and row["derivative_replays"] == t*16*2*36 and row["peak_bytes"] > 0
                and all(np.isfinite(row[k]) for k in METRICS), "fit accounting")
        events(row["counts"], 4*(t-prev))
        require(2*(t-prev) <= row["counts"]["source_empty"] <= 3*(t-prev), "sampling stratum")
        if t in CHECKS:
            checks[str(t)] = {}
            for k, empty in (("dev", dev_empty), ("reserved", 128)):
                events(row[k], 256, empty)
                require(row[k] == done["development"][str(t)][k], "diagnostics changed")
                checks[str(t)][k] = diagnosis(row[k])
        prev, unique, reuse, seconds = t, row["unique"], row["max_reuse"], row["seconds"]
    require(done["unique"] == unique and set(done["development"]) == set(checks)
            and 0 < done["seconds"] <= request["seconds"]+2, "fit completion")
    return dict(job=path.name, checkpoint=done["ema_sha"], schedule=done["schedule_sha"],
                config=sha(path/"config.json"), cache=cfg["identity"]["cache_sha"], unique=unique,
                max_reuse=reuse, seconds=done["seconds"], checks=checks), ids


def training(root=EVIDENCE):
    records, costs = ledger(root)
    base = root/"jobs"
    audits, fits, draw = {}, {}, {}
    for job, req in records.items():
        if req["stage"] == "audit":
            audits[job] = audit(base/job, req["seed"])
    for job, req in records.items():
        if req["stage"] != "train":
            continue
        seed = req["seed"]
        _, audit_id, arm = req["args"]
        require(audit_id in audits and records[audit_id]["seed"] == seed, "unverified training preflight")
        fit, ids = fitted(base/job, req, audits[audit_id], sha(base/audit_id/"audit.json"), provenance(seed)[2])
        ref = (fit["schedule"], fit["unique"], fit["max_reuse"], ids)
        require(draw.setdefault(seed, ref) == ref, "mismatched training draws")
        group = fits.setdefault(str(seed), {})
        require(arm not in group, "duplicate successful fit")
        group[arm] = fit
    missing = [f"{s}/{a}" for s in SEEDS for a in ARMS if a not in fits.get(str(s), {})]
    checks = {j: dict(seed=records[j]["seed"], parameters=d["parameters"],
                     estimated_update_hours=d["estimated_update_hours"], peak_bytes=d["peak_bytes"],
                     train_groups=d["counts"], replay=d["replay"]) for j, d in audits.items()}
    return dict(ledger=costs, audits=checks, fits=fits, missing_fits=missing,
                nominal_per_fit=dict(updates=STEPS, native_descents=STEPS*16*(6+3*36),
                     derivative_replays=STEPS*16*2*36, layouts_with_replacement=STEPS*4),
                notes=["Completed fits only. Reserved panels contain 128 initial failures and 128 mixed panels.",
                       "Diagnostic additions are an upper bound over three times as many recipient outputs.",
                       "Timings exclude the separately trained solver, reader and reused cached source records."])


REPLAYS = ("left", "right", "without", "displace")
PARALLEL = ("simultaneous", "parallel_private")
SEQUENTIAL = (*ARMS, *REPLAYS, *FIXED)
METHODS = (*SEQUENTIAL, *PARALLEL)
TIMED = (*ARMS, *FIXED, *PARALLEL)
INDEX = {name: i for i, name in enumerate(METHODS)}
DECISIONS = {"winner", "action", "rms", "support", "edges", "keep", "scores", "energy"}
LABELS = ("strict", "shortest", "exact")
TEST = "042b968e8853da0b0b49c51ca65f9ac62730bdbe31042b69a5e48f9491d14255"


def checked_arrays(path, n, offset=0):
    """No grid contents required. Reconstruct every winner from the sealed scores."""
    with np.load(path/"groups.npz", allow_pickle=False) as archive:
        p = dict(archive)
    with np.load(path/"decisions.npz", allow_pickle=False) as decisions:
        require(set(decisions.files) == DECISIONS and all(np.array_equal(decisions[k], p[k])
                for k in DECISIONS), "released flags differ from sealed choices")
    require(set(p) == DECISIONS | set(LABELS) | {"first", "layout"} and
            np.array_equal(p["layout"], np.arange(offset, offset+n)), "layout identity")
    for k in (*LABELS, "first", "keep", "energy", "scores"):
        require(p[k].shape == (n, len(METHODS), 8), "wrong proposal bank")
    require(all(p[k].dtype == np.bool_ for k in (*LABELS, "keep")) and
            not (p["exact"] & ~p["strict"]).any() and not (p["strict"] & ~p["shortest"]).any(),
            "inconsistent candidate outcomes")
    for k in ("scores", "energy", "rms"):
        require(p[k].dtype.kind == "f" and np.isfinite(p[k]).all(), "nonfinite scores or displacement")
    for k in ("first", "winner", "edges", "action", "support"):
        require(p[k].dtype.kind in "iu", "nonintegral index, action or support")
    first = p["first"]
    i = np.arange(8)
    require(((0 <= first) & (first <= i)).all() and np.array_equal(first, np.take_along_axis(first, first, 2)),
            "invalid duplicate pointer")
    for k in LABELS:
        require(np.array_equal(np.take_along_axis(p[k], first, 2), p[k]), "inconsistent duplicate hits")
    e = p["energy"]
    lower = e[..., None] > e[..., None, :]
    earlier = (e[..., None] == e[..., None, :]) & (i[:, None] > i)
    same = first[..., None] == first[..., None, :]
    keep = ~(same & (lower | earlier)).any(-1)
    pick = np.where(keep, p["scores"], -np.inf).argmax(-1)
    require(np.array_equal(keep, p["keep"]) and np.array_equal(pick, p["winner"]), "reader replay")
    edges = p["edges"]
    require(edges.shape == (n, 4, 2) and (np.sort(edges[:, :, 0], 1) == np.arange(4)).all()
            and np.array_equal(edges[:, :, 1], np.roll(edges[:, :, 0], -1, 1)), "cyclic routing")
    a, s, r = p["action"], p["support"], p["rms"]
    require(a.shape == s.shape == r.shape == (n, len(METHODS), 4) and s.dtype == np.uint8
            and s.max() <= 72 and r.min() >= 0 and np.array_equal(r == 0, s == 0)
            and not ((a <= 0) & (s != 0)).any(), "invalid sparse writes")
    for name in METHODS:
        action = a[:, INDEX[name]]
        static = name in (*FIXED, "simultaneous")
        require((action == -1).all() if static else ((action >= 0) & (action <= 2)).all(),
                "unexpected action")
    for k in (*LABELS, "energy", "first", "scores"):
        v = p[k]
        require((v[:, :len(SEQUENTIAL), :4] == v[:, :1, :4]).all()
                and np.array_equal(v[:, -2, :4], v[:, -1, :4]), "original nominees changed")
        if k == "first":
            continue
        base = v[:, INDEX["fixed_0"]]
        for j in (1, 2, 3):
            mixed = np.concatenate((v[:, INDEX["fixed_4"], :4+j], base[:, 4+j:]), 1)
            require(np.array_equal(v[:, INDEX[FIXED[j]]], mixed), "unmatched hybrid policy")
        for name in (*ARMS, *REPLAYS, "parallel_private"):
            idx = INDEX[name]
            native = base if name != "parallel_private" else v[:, INDEX["simultaneous"]]
            require(not ((v[:, idx, 4:] != native[:, 4:]) & (s[:, idx] == 0)).any(),
                    "identity did not preserve the untreated outcome")
    result = {k: np.take_along_axis(p[k], pick[..., None], 2).squeeze(2) for k in LABELS}
    result.update(hits=p["strict"], available=p["strict"].any(2), action=a, rms=r, support=s)
    return result


def compare(x, y, mask=None):
    """Resample the same layouts for both fits, including zero eligible rows."""
    require(x.shape == y.shape and x.ndim == 2, "unpaired outcomes")
    mask = np.ones_like(x, dtype=bool) if mask is None else mask
    require(mask.shape == x.shape and mask.dtype == np.bool_, "eligibility shape")
    d = (x.astype(int)-y.astype(int))*mask
    q = ratio(d.sum(0), mask.sum(0))
    return dict(change_pp=q["points"], low_pp=q["low"], high_pp=q["high"],
                by_seed_pp=[float(100*v.sum()/m.sum()) if m.any() else None
                            for v, m in zip(d, mask, strict=True)],
                gains=int((d > 0).sum()), losses=int((d < 0).sum()),
                gains_by_seed=(d > 0).sum(1).tolist(), losses_by_seed=(d < 0).sum(1).tolist())


def mechanism(hits, failed):
    """All four recipient positions are retained for every failed-source group."""
    both, l, r, none, shuffled = [hits[:, :, INDEX[k], 4:].astype(int)
                                  for k in ("paired", *REPLAYS)]
    def summarize(value):
        z = (value*failed[..., None]).sum(2)
        q = ratio(z.sum(0), 4*failed.sum(0))
        return dict(change_pp=q["points"], low_pp=q["low"], high_pp=q["high"],
                    total_by_seed=z.sum(1).tolist())
    return dict(recipients=int(4*failed.sum()),
                both_only=summarize(both*(1-l)*(1-r)*(1-none)),
                lost_vs_any=summarize((1-both)*np.maximum.reduce([l, r, none])),
                reverse_all=summarize((1-both)*l*r*none),
                paired_minus_left=summarize(both-l), paired_minus_right=summarize(both-r),
                paired_minus_without=summarize(both-none), interaction=summarize(both-l-r+none),
                aligned_minus_displaced=summarize(both-shuffled))


def timing_by_seed(measured):
    """Measure paired throughput against concurrent width and private controls."""
    require(set(measured) == set(SEEDS), "missing timing deployment")
    out = {}
    for seed, methods in measured.items():
        require(set(methods) == set(TIMED), "incomplete standalone timings")
        n = len(methods["paired"]["seconds"])
        require(n == 12, "timing blocks")
        draws = np.random.default_rng(27611).multinomial(n, np.full(n, 1/n), size=20000)
        reference = np.asarray(methods["paired"]["seconds"])
        rows = {}
        for name in TIMED:
            sec, mem = [np.asarray(methods[name][k]) for k in ("seconds", "extra_bytes")]
            require(sec.shape == mem.shape == (n,) and np.isfinite(sec).all() and (sec > 0).all()
                    and mem.dtype.kind in "iu" and (mem > 0).all(), "invalid deployment timing")
            speed = (np.einsum("ab,b->a", draws, sec, optimize=False) /
                     np.einsum("ab,b->a", draws, reference, optimize=False))
            lo, hi = np.quantile(speed, [.025, .975])
            rows[name] = dict(ms_per_layout=float(1000*sec.mean()/BATCH),
                              p95_batch_ms=float(1000*np.quantile(sec, .95)),
                              peak_extra_bytes=int(mem.max()), paired_speedup=float(sec.mean()/reference.mean()),
                              low=float(lo), high=float(hi))
        out[str(seed)] = dict(blocks=n, methods=rows)
    return out


def evaluate(d):
    """All statistics use complete paired fits. Never condition across different draws."""
    h, a, chosen = d["hits"], d["available"], d["strict"]
    require(h.shape == (len(SEEDS), h.shape[1], len(METHODS), 8) and np.array_equal(h.any(3), a)
            and chosen.shape == a.shape and not (chosen & ~a).any(), "misaligned deployments")
    failures = ~h[:, :, 0, :4].any(2)
    other_failures = ~h[:, :, INDEX["simultaneous"], :4].any(2)
    rates, paired, conditional, actions = {}, {}, {}, {}
    for name, i in INDEX.items():
        m = other_failures if name in PARALLEL else failures
        rates[name] = dict(**{k+"_pct": float(100*d[k][:, :, i].mean()) for k in (*LABELS, "available")},
                           selected_by_seed=chosen[:, :, i].sum(1).tolist(),
                           available_by_seed=a[:, :, i].sum(1).tolist(),
                           overlooked=int((a[:, :, i] & ~chosen[:, :, i]).sum()))
        conditional[name] = dict(selected=int(chosen[:, :, i][m].sum()), available=int(a[:, :, i][m].sum()),
                                 selected_by_seed=(chosen[:, :, i] & m).sum(1).tolist())
        if i:
            paired[name] = {k: compare(v[:, :, 0], v[:, :, i]) for k, v in
                            (("strict", chosen), ("available", a))}
            if name in ("private", "single", "fixed_0", *PARALLEL):
                for k in ("shortest", "exact"):
                    paired[name][k] = compare(d[k][:, :, 0], d[k][:, :, i])
            if name in SEQUENTIAL:
                for k, v in (("strict", chosen), ("available", a)):
                    conditional[name]["paired_minus_"+k] = compare(v[:, :, 0], v[:, :, i], m)
        if name not in (*FIXED, "simultaneous"):
            ids, support, rms = (d[k][:, :, i] for k in ("action", "support", "rms"))
            actions[name] = dict(counts=np.bincount(ids.ravel(), minlength=3).tolist(),
                                 failed_counts=np.bincount(ids[m].ravel(), minlength=3).tolist(),
                                 average_support=float(support.mean()), rms_mean=float(rms.mean()),
                                 active_zero_write=int(((ids > 0) & (support == 0)).sum()))
    primary = paired["private"]["strict"]
    def positive(q):
        return q["low_pp"] is not None and q["low_pp"] > 0 and min(q["by_seed_pp"]) > 0
    fixed = (*FIXED, "simultaneous")
    best = max(fixed, key=lambda x: rates[x]["strict_pct"])
    gates = dict(primary=positive(primary), single=positive(paired["single"]["strict"]),
                 above_fixed_on_average=all(paired[k]["strict"]["change_pp"] > 0 for k in fixed),
                 above_fixed_lower_bounds=all(paired[k]["strict"]["low_pp"] is not None
                     and paired[k]["strict"]["low_pp"] > 0 for k in fixed),
                 improved_availability=all(paired[k]["available"]["change_pp"] > 0 for k in (*fixed, "private")))
    result = dict(layouts=h.shape[1], deployments=int(failures.size), seeds=list(SEEDS),
                  rates=rates, paired_minus=paired, primary=primary, gates=gates,
                  strongest_observed_fixed=best, primary_pass=gates["primary"],
                  source_failures=failures.sum(1).tolist(), parallel_source_failures=other_failures.sum(1).tolist(),
                  conditional=conditional, mechanism=mechanism(h, failures), actions=actions)
    result["parallel_private_minus_simultaneous"] = {
        k: compare(v[:, :, -1], v[:, :, -2], mask) for k, v, mask in
        (("strict", chosen, None), ("available", a, None), ("failed_strict", chosen, other_failures),
         ("failed_available", a, other_failures))}
    # These are descriptive decompositions of the practical gap, not new endpoints.
    result["against_width"] = {}
    for name in ("fixed_0", "simultaneous"):
        delta = paired[name]["strict"]["change_pp"]
        coverage = paired[name]["available"]["change_pp"]
        result["against_width"][name] = dict(strict_pp=delta, availability_pp=coverage,
                                             selection_error_reduction_pp=delta-coverage)
    return result


def eval_code(root):
    return dict(code(), **{"recovery_eval.py": sha(HERE/"recovery_eval.py"),
                          "pg_eval.py": sha(HERE.parent/"paired_generation/pg_eval.py"),
                          "metrics.py": sha(HERE.parent/"prefix_memory/metrics.py"),
                          "fresh.json": sha(root/"fresh.json"),
                          "evaluate.slurm": sha(HERE.parent/"replication/measure.slurm")})


def diagnostics(summary, dev_empty):
    names = (*ARMS, "tail_noise", "fresh_noise")
    require(set(summary) == {"dev"} and set(summary["dev"]) == set(names), "diagnostic identity")
    counts = summary["dev"]
    out = {}
    for method in names:
        c = counts[method]
        events(c, 256, dev_empty)
        for key in ("source_empty", "base_available", "base_selected", "failed_base_selected"):
            require(c[key] == counts["paired"][key], "diagnostic source mismatch")
        if method not in ARMS:
            require(c["identity"] == 256*4, "ordinary opportunity control")
        out[method] = dict(failed=dev_empty, failed_native=c["failed_base_available"],
                           failed_oracle=c["failed_oracle_available"], failed_oracle_selected=c["failed_oracle_selected"],
                           oracle_additions=c["oracle_additions"])
        if method in ARMS:
            out[method].update(added=c["added"], lost=c["lost"],
                               missed_oracle_additions=c["oracle_additions"]-c["added"])
    return out


def next_test(result, fits):
    """Keep deployment failures and extra-compute opportunities separate."""
    data = [fits[str(s)]["paired"]["checks"][str(STEPS)]["reserved"] for s in SEEDS]
    reserved = {k: sum(q[k] for q in data) for k in
                ("failed", "failed_native_available", "oracle_additions", "unrealized_additions", "added", "lost")}
    current = result["paired_minus"]["fixed_0"]
    vs_parallel = result["paired_minus"]["simultaneous"]["strict"]
    if current["available"]["change_pp"] <= 0:
        if reserved["oracle_additions"] == 0:
            question = "Test new proposal fields on failed sources. No extra solution appeared in the reserved action union."
        elif reserved["lost"] > reserved["added"]:
            question = "Test a gate trained to retain native successes and compare its harms on failed sources."
        else:
            question = "Compare joint action prediction against matched noise on a larger failure cohort before scaling."
    elif current["strict"]["change_pp"] <= 0:
        question = "Check whether the frozen reader overlooks new correct answers on the changed candidate distribution."
    elif not result["primary_pass"]:
        question = "Test whether earlier donors add information beyond the private adapter on the same initial misses."
    elif vs_parallel["low_pp"] is None or vs_parallel["low_pp"] <= 0:
        question = "Compare to simultaneous starts at equal elapsed time before increasing the number of waves."
    else:
        question = "Replicate across fresh generator fits and measure accuracy at equal elapsed time."
    return dict(reserved_counts=reserved, exploratory_followup=question)


def scoring(root, fits):
    test = read(root/"fresh.json")["test"]
    require((test["sha256"], test["rows"], test["seed"], test["excludes"]) ==
            (TEST, 2*HALF, 8054631, 218136), "held-out split")
    records, costs = ledger(root/"eval", scoring=True)
    frozen = eval_code(root)
    shards, clocks, diagnostic = {}, {}, {}
    for job, req in records.items():
        seed = req["seed"]
        part, paired, single, private = req["args"]
        ids = dict(paired=paired, single=single, private=private)
        directory = root/"eval/jobs"
        base = directory/job
        if not base.exists():
            base = directory/str(seed)/job
        device(base, seed)
        meta = read(base/"evaluation.json")
        key = seed, part
        offset = 0 if part == "first" else HALF
        require(key not in shards and (meta["seed"], meta["part"]) == key and meta["n"] == HALF
                and meta["start"] == offset and meta["batch"] == BATCH and meta["source"] == test
                and tuple(meta["methods"]) == METHODS and set(meta["fits"]) == set(ARMS),
                "evaluation cohort, methods or shard mismatch")
        require(all(meta["code"][k] == v for k, v in frozen.items()) and
                0 < meta["seconds"] <= req["seconds"]+2, "evaluation code or time")
        for arm in ARMS:
            fit = fits[str(seed)][arm]
            expected = {k: fit[k] for k in ("job", "checkpoint", "schedule", "cache", "config")}
            require(fit["job"] == ids[arm] and expected == meta["fits"][arm], "wrong evaluation fit")
        require(sha(base/"groups.npz") == meta["groups_sha"] and sha(base/"decisions.npz") == meta["choice_sha"]
                and digest(meta["private_sha"]), "held-out archive receipts")
        shards[key] = checked_arrays(base, HALF, offset)
        if part == "first":
            clocks[seed] = meta["timing"]
            diagnostic[str(seed)] = diagnostics(meta["diagnostic"], provenance(seed)[2])
            for arm in ARMS:
                previous = fits[str(seed)][arm]["checks"][str(STEPS)]["dev"]
                require(previous == diagnosis(meta["diagnostic"]["dev"][arm]), "development replay")
        else:
            require(meta["timing"] is None and meta["diagnostic"] is None, "duplicate timing or diagnostic")
    require(len(shards) == 4, "need all four verified evaluation shards")
    def stack(k):
        return np.stack([np.concatenate([shards[s, p][k] for p in ("first", "last")]) for s in SEEDS])
    result = evaluate({k: stack(k) for k in next(iter(shards.values()))})
    result["diagnosis"] = next_test(result, fits)
    result.update(test_sha=TEST, ledger=costs, timing=timing_by_seed(clocks), diagnostic=diagnostic,
                  mean_descents=336, serial_depth=dict(paired=84, single=84, private=42, simultaneous=42),
                  notes=[
        "Each fitted pair evaluates the same layouts. Paired intervals resample all layout IDs jointly 20,000 times.",
        "The primary comparison is paired minus separately fitted private. Other intervals are descriptive.",
        "A missing interval indicates no observed variation or no eligible observations. It gives no equivalence claim.",
        "The strongest fixed policy is named by observed accuracy. Read all paired contrasts for uncertainty.",
        "Conditional results pool solver-layout failures of the first four, preserving fit pairing when resampling.",
        "Sequential width uses fixed_0. The parallel rows have a separate common draw and failure subset.",
        "Private needs only its own information. The ordinary private timing executes two waves, parallel_private packs both.",
        "A timing ratio above one means higher paired throughput. Times cover batch 16 and include returning the grid.",
        "Diagnostic oracle counts compare 12 recipient outputs. The two noise controls cannot use these choices in deployment.",
        "The natural development sample has only seven and eight source failures by seed. Opportunity counts are descriptive."
    ])
    return result


def report(root=EVIDENCE, training_only=False):
    fits = training(root)
    if training_only:
        return fits
    require(not fits["missing_fits"], "evaluation requires all six complete fits")
    return dict(training=fits, test=scoring(root, fits["fits"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=EVIDENCE)
    cli.add_argument("--training-only", action="store_true")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    summary = report(args.root, args.training_only)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False, sort_keys=True)+"\n")
    print(summary["missing_fits"] if args.training_only else summary["test"]["primary"])
