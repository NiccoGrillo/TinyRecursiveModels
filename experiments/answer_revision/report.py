"""Audit recurrent answer revision from CPU-readable experiment receipts.

--training-only reports only completed, accepted jobs. Partial runs contribute
to elapsed allocation time but cannot supply metrics or checkpoints.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..recovery_generator.recovery_report import device, digest, read, require, sha

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE/"evidence"
CACHE = {17: "9702898", 53: "9702899"}
CACHE_SHA = {17: "068dceacc997f94e6cf1d55ed49d5080b561d1d9302188e33accfb9d5068211c",
             53: "1d4fd9345dc7505390902bfcc8a87d92fc0cb354f11af073d929a0bcda8d9de6"}
READER_SHA = "af51bc3a5180b76cea9e2d5418d58dcbcca3add3792156210c6950642a27cc6b"
SEEDS, ARMS = tuple(CACHE), ("paired", "private")
STEPS, RESERVED, BATCH, PARAMETERS = 8000, 8192, 8, 137768
CHECKS = (250, 1000, 2000, 4000, 6000, 8000)
METRICS = ("loss", "nll", "rank", "final_nll", "edit_rate", "target_rate", "direct_copy_rate",
           "edit_recall", "gradient")
EVENTS = ("layouts", "source_empty", "base_selected", "available", "selected", "added",
          "rescued", "harmed", "failed_selected", "novel_valid", "requires_new",
          "unique_revised", "different_workers", "successful_workers", "repaired_workers",
          "spoiled_workers", "changed_cells", "copied_peer_cells", "unsupported_cells",
          "single_copy_repairs", "multi_copy_repairs", "novel_repairs")


def ledger(root, scoring=False):
    """Sum every reservation, including failures, before using completed runs."""
    with (root/"allocation.psv").open(newline="") as src:
        entries = list(csv.DictReader(src, delimiter="|"))
    raw = {e["JobIDRaw"]: e for e in entries}
    require(len(raw) == len(entries), "duplicate accounting job")
    complete, failed, pending = {}, [], []
    total = 0
    for line in (root/"jobs.txt").read_text().splitlines():
        if not line.strip():
            continue
        job, tag, minutes, task, seed, *args = line.split()
        require(job.isdecimal() and job in raw and 0 < int(minutes) <= 540 and int(seed) in CACHE,
                "unknown job, duration or solver")
        row, seed = raw.pop(job), int(seed)
        if scoring:
            require(tag.startswith("repair") and task == "evaluate" and len(args) == 2
                    and all(v.isdecimal() for v in args), "evaluation request")
        else:
            require(tag.startswith("revise") and task in ("audit", "train")
                    and len(args) == (1 if task == "audit" else 3) and args[0] == CACHE[seed]
                    and (task == "audit" or (args[1].isdecimal() and args[2] in ARMS)),
                    "training request")
        state = row["State"].split()[0].rstrip("+")
        seconds = int(row["ElapsedRaw"])
        require(int(row["TimelimitRaw"]) == int(minutes) and 0 <= seconds <= int(minutes)*60+60,
                "job limit or elapsed time")
        detail = dict(job=job, stage=task, seed=seed, args=args, seconds=seconds,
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
    packages = {"paired_generation": "pg.py pg_cache.py", "answer_archive": "reader.py budget.py",
                "reader_challenge": "challengers.py", "conditional_paths": "branches.py feedback.py proposal.py",
                "alternative_descent": "backbone.py", "prefix_memory": "io_utils.py",
                "answer_revision": "revision.py revise.py rivals.py LOCK.md"}
    source = {f: sha(HERE.parent/package/f) for package, files in packages.items() for f in files.split()}
    source.update({"run.slurm": sha(HERE.parent/"replication/revision.slurm"),
                   "validation.json": sha(HERE.parent/"conditional_paths/evidence/validation.json")})
    return source


def provenance(seed):
    frozen = code()
    readers = HERE.parent/"replication/evidence/jobs/9712073/train/9712073/done.json"
    rec = read(readers)
    ref, = [v for v in rec["fits"] if v["arm"] == "no_energy" and v["seed"] == seed]
    require(sha(readers) == READER_SHA and ref["steps"] == 9600
            and all(rec["config"]["code"][k] == frozen[k]
                    for k in ("reader.py", "budget.py", "challengers.py")), "reader provenance")
    caches = {}
    for s, job in CACHE.items():
        path = HERE.parent/"paired_generation/evidence/jobs"/job/"done.json"
        cache = read(path)
        cfg = cache["config"]
        require(sha(path) == CACHE_SHA[s] and cfg["seed"] == s
                and all(frozen[k] == v for k, v in cfg["files"].items()), "cache provenance")
        caches[str(s)] = dict(job=job, sha=CACHE_SHA[s], source=cfg)
        if seed == s:
            train = [r for r in cache["files"] if r["split"] == "train" and r["start"] >= 24576]
            dev, = [r for r in cache["files"] if r["split"] == "dev"]
            groups = [sum(r[k] for r in train) for k in ("none", "mixed")]
            groups.append(sum(r["stop"]-r["start"] for r in train))
    require(groups[2] == 40960 and dev["stop"]-dev["start"] == 256, "training range")
    return dict(seed=seed, cache=caches, code=frozen, reader=ref["ema_sha"]), groups, dev


def events(c, empty, mixed, arm):
    """Separate panel, worker and cell denominators and reconcile signed changes."""
    require(set(c) == set(EVENTS) and all(type(v) is int and v >= 0 for v in c.values()),
            "invalid event dictionary")
    n, base, total = c["layouts"], c["base_selected"], c["selected"]
    source, added = n-empty, c["added"]
    require(n == 256 and c["source_empty"] == empty and 0 <= mixed <= source and base <= source
            and added <= empty and total <= c["available"] == source+added, "panel totals")
    require(total-base == c["rescued"]-c["harmed"]
            and c["harmed"] <= min(base, n-total) and c["rescued"] <= min(n-base, total)
            and c["failed_selected"] <= min(added, c["rescued"])
            and c["rescued"]-c["failed_selected"] <= source-base, "paired switches")
    active = c["different_workers"]
    fixed, lost = c["repaired_workers"], c["spoiled_workers"]
    old_valid = c["successful_workers"]-fixed+lost
    require(4*(source-mixed)+mixed <= old_valid <= 4*source-mixed
            and c["successful_workers"] <= 4*n and fixed <= 4*n-old_valid
            and lost <= old_valid and fixed+lost <= active <= 4*n, "worker totals")
    require(c["requires_new"] <= added <= c["novel_valid"] <= min(n, c["unique_revised"],
            c["successful_workers"]) and c["unique_revised"] <= active and added <= fixed
            and c["requires_new"] <= c["novel_repairs"], "novel revisions")
    require(fixed == c["single_copy_repairs"]+c["multi_copy_repairs"]+c["novel_repairs"]
            and active <= c["changed_cells"] <= 900*active
            and c["changed_cells"] == c["copied_peer_cells"]+c["unsupported_cells"]
            and c["single_copy_repairs"]+2*c["multi_copy_repairs"] <= c["copied_peer_cells"]
            and c["novel_repairs"] <= c["unsupported_cells"], "edit partition")
    require(arm != "private" or c["copied_peer_cells"] == 0, "private copy from another start")
    return dict(**c, net_selected=total-base, missed_additions=added-c["failed_selected"],
                source_valid_workers=old_valid, net_valid_workers=fixed-lost)


def check_update(row, arm):
    require(all(np.isfinite(row[k]) and row[k] >= 0 for k in METRICS)
            and row["direct_copy_rate"] <= row["edit_rate"] <= 1
            and row["target_rate"] <= 1 and row["edit_recall"] <= 1
            and (arm != "private" or row["direct_copy_rate"] == 0)
            and np.isclose(row["loss"], row["nll"]+.08*row["rank"], rtol=2e-5, atol=1e-6),
            "invalid update metrics")


def audit(path, seed):
    device(path, seed)
    d = read(path/"audit.json")
    identity, groups, dev = provenance(seed)
    ids = d["diagnostic_ids"]
    require(d["status"] == "pass" and d["identity"] == identity and d["train_groups"] == groups
            and d["parameters"] == PARAMETERS and d["peak_bytes"] > 0 and len(ids) == len(set(ids)) == 256
            and 0 <= min(ids) <= max(ids) < RESERVED and ids[:128] == sorted(ids[:128])
            and ids[128:] == sorted(ids[128:]), "preflight identity or diagnostics")
    replay = d["replay"]
    require(all(np.isfinite(replay[k]) and replay[k] > 0 for k in ("own", "displace", "unlinked"))
            and 0 <= replay["correct_anchors"] < BATCH*4
            and 0 < replay["changed_targets"] <= BATCH*4*900
            and 0 < replay["disagreement"] <= BATCH*4*900, "peer replay")
    for arm in ARMS:
        g = d["gradients"][arm]
        require(set(g) == {"history", "local", "attention", "feedback", "output", "new", "gate", "pointer"}
                and all(np.isfinite(x) and x > 0 for x in g.values()), "missing gradient")
    require(tuple(r["arm"] for r in d["timing"]) == ARMS*5, "arm coverage")
    for row in d["timing"]:
        check_update(row, row["arm"])
        require(np.isfinite(row["seconds"]) and row["seconds"] > 0, "preflight timing")
    elapsed = sum(r["seconds"] for r in d["timing"][2:])/8
    require(np.isclose(d["seconds"], elapsed) and np.isclose(d["estimated_update_hours"], elapsed*STEPS/3600),
            "preflight time estimates")
    events(d["probe"]["reserved"], 128, 128, "paired")
    events(d["probe"]["dev"], dev["none"], dev["mixed"], "paired")
    return d


def fitted(path, request, preflight, audit_sha, dev):
    seed, arm = request["seed"], request["args"][2]
    device(path, seed)
    cfg, done = read(path/"config.json"), read(path/"done.json")
    expected = dict(identity=preflight["identity"], seed=seed, arm=arm, steps=STEPS, rounds=4,
                    batch=BATCH, ema=.995, warmup=400, peak_lr=.00035, parameters=PARAMETERS,
                    audit=request["args"][1], audit_sha=audit_sha, reserved=RESERVED,
                    train_groups=preflight["train_groups"], diagnostic_ids=preflight["diagnostic_ids"])
    require((done["arm"], done["seed"], done["steps"], done["config"]) == (arm, seed, STEPS, cfg)
            and cfg == expected and digest(done["schedule_sha"]) and digest(done["ema_sha"]),
            "fit receipt mismatch")
    if (path/"ema_8000.pt").exists():
        require(sha(path/"ema_8000.pt") == done["ema_sha"], "checkpoint changed")
    logs = [json.loads(v) for v in (path/"train.jsonl").read_text().splitlines()]
    steps = sorted([1, 10, 250, *range(100, STEPS+1, 100)])
    require([row["step"] for row in logs] == steps, "missing training iterations")
    prev, unique, reuse, seconds, peak = 0, 0, 0, 0, 0
    checks, exposure = {}, []
    for row in logs:
        t = row["step"]
        require(row["updates"] == t-prev and row["draws"] == t*BATCH
                and max(1, unique) <= row["unique"] <= min(unique+(t-prev)*BATCH, 40960)
                and max(1, reuse) <= row["max_reuse"] <= reuse+(t-prev)*BATCH
                and row["unique"]*row["max_reuse"] >= t*BATCH and row["seconds"] >= seconds
                and row["peak_bytes"] >= max(1, peak), "fit accounting")
        check_update(row, arm)
        exposure.append((row["unique"], row["max_reuse"], row["target_rate"]))
        if t in CHECKS:
            checks[str(t)] = dict(training_window={k: row[k] for k in ("updates", *METRICS)})
            for k, empty, mixed in (("dev", dev["none"], dev["mixed"]), ("reserved", 128, 128)):
                require(row[k] == done["development"][str(t)][k], "diagnostics changed")
                checks[str(t)][k] = events(row[k], empty, mixed, arm)
        else:
            require("dev" not in row and "reserved" not in row, "unregistered evaluation step")
        prev, unique, reuse, seconds, peak = (t, row["unique"], row["max_reuse"], row["seconds"],
                                               row["peak_bytes"])
    require(done["unique"] == unique and set(done["development"]) == set(checks)
            and max(.001, seconds-.001) <= done["seconds"] <= request["seconds"]+2, "fit completion")
    return dict(job=path.name, checkpoint=done["ema_sha"], schedule=done["schedule_sha"],
                config=sha(path/"config.json"), audit=cfg["audit"], unique=unique, draws=STEPS*BATCH,
                max_reuse=reuse, seconds=done["seconds"], peak_bytes=peak, checks=checks), exposure


def training(root=EVIDENCE):
    records, costs = ledger(root)
    base = root/"jobs"
    audits, fits, draws = {}, {}, {}
    for job, req in records.items():
        if req["stage"] == "audit":
            audits[job] = audit(base/job, req["seed"])
    for job, req in records.items():
        if req["stage"] != "train":
            continue
        seed = req["seed"]
        _, audit_id, arm = req["args"]
        require(audit_id in audits and records[audit_id]["seed"] == seed, "unverified training preflight")
        arms = fits.setdefault(str(seed), {})
        require(arm not in arms, "duplicate successful arm")
        arms[arm], draw = fitted(base/job, req, audits[audit_id], sha(base/audit_id/"audit.json"),
                                 provenance(seed)[2])
        trace = (arms[arm]["schedule"], audits[audit_id]["diagnostic_ids"], draw)
        require(draws.setdefault(seed, trace) == trace, "paired schedules, targets or exposures differ")
    accepted = {job: dict(seed=records[job]["seed"], parameters=d["parameters"], groups=d["train_groups"],
                          seconds_per_update=d["seconds"], peak_bytes=d["peak_bytes"], parity=d["replay"],
                          gradients=d["gradients"]) for job, d in audits.items()}
    complete = all(set(fits.get(str(s), {})) == set(ARMS) for s in SEEDS) and not costs["pending"]
    return dict(complete=complete, audits=accepted, fits=fits, accounting=costs,
                notes=["Only final step 8000 EMAs are eligible. Paired fits must match schedule and target-rate histories within seed.",
                       "The reserved and development panels use four originals and four revisions. They are diagnostic only.",
                       "Each split contains 256 panels, 1,024 workers and 921,600 cells. Reserved contains 128 all-failed and 128 mixed.",
                       "unique_revised counts worker outputs differing from every original, including repeated drafts.",
                       "unsupported_cells and novel_repairs refer to the observed A/B pair. Private uses B equal to A.",
                       "requires_new counts failed-source panels with a successful draft using a symbol absent from all four originals.",
                       "Training windows average the preceding logged updates. No checkpoint is selected by these diagnostics."])


TEST = "0e501df21bbd5ca3113343dafd101ce1041cf26bd775f5bfff8fb8851f900246"
N, REPS, EVAL_BATCH = 16384, 12, 16
WIDTH = tuple(f"width{k}" for k in range(8, 13))
SITES = ("site_paired", "site_private", "site_all_peers")
REPLAY = ("own", "displace", "unlinked")
DRAFTS = (*ARMS, *REPLAY, *SITES)
METHODS = (*DRAFTS, *WIDTH)
TIMED = (*ARMS, *SITES, *WIDTH)
INDEX = {name: j for j, name in enumerate(METHODS)}
LABELS = ("strict", "shortest", "exact")
SEALED = {"order", "scores", "choice", "edits", "borrowed", "absent"}


def evaluation_code():
    mapping = code()
    mapping.update({"EVALUATION.md": sha(HERE/"EVALUATION.md"),
                    "revision_eval.py": sha(HERE/"revision_eval.py"),
                    "fresh.json": sha(EVIDENCE/"fresh.json"),
                    "metrics.py": sha(HERE.parent/"prefix_memory/metrics.py"),
                    "evaluate.slurm": sha(HERE.parent/"replication/repair.slurm")})
    return mapping


def validate(p, n=N):
    """Reconstruct every no-energy choice including unseen-winner checks."""
    require(set(p) == SEALED | set(LABELS) | {"first", "layout"}
            and p["layout"].dtype.kind in "iu" and np.array_equal(p["layout"], np.arange(n)),
            "wrong layout IDs or arrays")
    full, action = (n, len(METHODS), 12), (n, len(DRAFTS), 4)
    for k in ("scores", "first", *LABELS):
        require(p[k].shape == full, "wrong panel "+k)
    first, scores, choice = p["first"], p["scores"], p["choice"]
    require(scores.dtype == np.float32 and np.isfinite(scores).all() and first.dtype == np.int16
            and choice.dtype == np.uint8 and choice.shape == full[:2], "wrong score or choice dtype")
    cols = np.arange(12)
    require(((0 <= first) & (first <= cols)).all()
            and np.array_equal(np.take_along_axis(first, first, 2), first), "bad duplicate pointers")
    for key in LABELS:
        require(p[key].dtype == bool and np.array_equal(p[key], np.take_along_axis(p[key], first, 2)),
                "inconsistent duplicate outcomes")
    require(not (p["exact"] & ~p["strict"]).any() and not (p["strict"] & ~p["shortest"]).any(),
            "impossible correctness flags")
    for key in (*LABELS, "first"):
        v = p[key]
        require((v[:, :, :8] == v[:, :1, :8]).all(), "protected originals changed")
        for width in range(8, 12):
            require(np.array_equal(v[:, INDEX[f"width{width}"], :width], v[:, -1, :width]),
                    "ordinary widths are not nested")
    sizes = np.asarray([12]*len(DRAFTS)+list(range(8, 13)))
    active = cols < sizes[:, None]
    require(not first[:, ~active].any() and not scores[:, ~active].any(), "unmasked width padding")
    pick = np.where((first == cols) & active, scores, -np.inf).argmax(2)
    require(np.array_equal(choice, pick), "duplicate-aware selection mismatch")
    order = p["order"]
    require(order.shape == (n, 4) and order.dtype == np.uint8 and (np.sort(order, 1) == np.arange(4)).all(),
            "invalid anchor assignment")
    for key in ("edits", "borrowed", "absent"):
        require(p[key].shape == action and p[key].dtype == np.int16
                and ((0 <= p[key]) & (p[key] <= 900)).all(), "invalid action "+key)
    # Every comparison uses the true directed next peer, including interventions.
    edits, borrowed, absent = (p[k] for k in ("edits", "borrowed", "absent"))
    proposed = first[:, :len(DRAFTS), 8:]
    parent = np.take_along_axis(first[:, 0, :4], order, 1)[:, None]
    peer = np.roll(parent, -1, axis=2)
    require(np.array_equal(edits == 0, proposed == parent)
            and not ((proposed == peer) & (borrowed != edits)).any()
            and not ((parent == peer) & (borrowed > 0)).any()
            and (borrowed+absent <= edits).all()
            and not ((proposed < 4) & (absent > 0)).any(), "inconsistent edit provenance")
    k, j, h = [INDEX[m] for m in SITES]
    require((edits[:, k:] <= 1).all() and np.array_equal(edits[:, k], (parent != peer)[:, 0])
            and np.array_equal(edits[:, k], borrowed[:, k]) and (edits[:, j] == 1).all()
            and (edits[:, h] == (parent != peer).any(2)).all() and not absent[:, h].any(),
            "raw one-site control mismatch")
    return p


def checked_arrays(path, n=N):
    with np.load(path/"groups.npz", allow_pickle=False) as archive:
        p = dict(archive)
    with np.load(path/"decisions.npz", allow_pickle=False) as decisions:
        require(set(decisions.files) == SEALED and all(np.array_equal(decisions[k], p[k])
                for k in SEALED.intersection(p)), "flags or decisions changed after sealing")
        p.update(dict(decisions))
    return validate(p, n)


def compare(x, y, mask=None, adjusted=False):
    """Paired layout bootstrap preserving both fits, including zero eligible rows."""
    require(x.shape == y.shape and x.ndim == 2 and x.dtype == y.dtype == bool, "outcome shapes")
    mask = np.ones_like(x) if mask is None else mask
    require(mask.shape == x.shape and mask.dtype == bool, "eligibility shape")
    d = (x.astype(int)-y)*mask
    num, den = d.sum(0), mask.sum(0)
    out = dict(n=int(den.sum()), n_by_seed=mask.sum(1).tolist(),
               change_pp=float(100*num.sum()/den.sum()) if den.sum() else None,
               by_seed_pp=[float(100*v.sum()/m.sum()) if m.any() else None
                           for v, m in zip(d, mask, strict=True)],
               gains=int((d > 0).sum()), losses=int((d < 0).sum()),
               gains_by_seed=(d > 0).sum(1).tolist(), losses_by_seed=(d < 0).sum(1).tolist())
    # Integer coding compresses equal (numerator, denominator) pairs without
    # assuming the two model fits constitute independent observations.
    base = len(x)+1
    val, counts = np.unique((num+len(x))*base+den, return_counts=True)
    lo, hi, low99, high99 = None, None, None, None
    if den.sum() and len(val) > 1:
        draws = np.random.default_rng(27611).multinomial(len(num), counts/len(num), size=20000)
        a = (draws*(val//base-len(x))).sum(1)
        b = (draws*(val % base)).sum(1)
        boot = 100*a[b > 0]/b[b > 0]
        if len(boot) and np.ptp(boot) > 0:
            lo, hi, low99, high99 = map(float, np.quantile(boot, [.025, .975, .005, .995]))
    out.update(low_pp=lo, high_pp=hi)
    if adjusted:
        out.update(low99_pp=low99, high99_pp=high99)
    return out


def rates(x):
    return dict(pct=float(100*x.mean()), count=int(x.sum()), by_seed=x.sum(1).tolist(),
                by_seed_pct=(100*x.mean(1)).tolist())


def outcome(data, key):
    hits = data[key]
    selected = np.take_along_axis(hits, data["choice"][..., None], 3).squeeze(3)
    available = hits.any(3)
    comparisons = [("paired", m) for m in METHODS if m != "paired"]
    comparisons.extend((m, "width8") for m in METHODS if m not in ("paired", "width8"))
    comparisons.append(("private", "site_private"))
    def pairs(c, primary=False):
        return {a+"-"+b: compare(c[:, :, INDEX[a]], c[:, :, INDEX[b]],
                adjusted=primary and a == "paired" and b in WIDTH) for a, b in comparisons}
    info = {}
    for i, method in enumerate(METHODS):
        y, possible = selected[:, :, i], available[:, :, i]
        info[method] = dict(selected=rates(y), available=rates(possible),
                            overlooked=int((possible & ~y).sum()))
    result = dict(rates=info, contrasts=pairs(selected, key == "strict"))
    if key == "strict":
        empty = ~available[:, :, INDEX["width8"]]
        result.update(availability=pairs(available),
                      failed_selected={"paired-"+m: compare(selected[:, :, 0], selected[:, :, INDEX[m]], empty)
                                       for m in METHODS[1:]},
                      failed_available={"paired-"+m: compare(available[:, :, 0], available[:, :, INDEX[m]], empty)
                                        for m in METHODS[1:]})
    return result


def mechanics(data):
    """Describe the actual revised grids and the signed changes after selection."""
    hits = data["strict"]
    choice = data["choice"]
    returned = np.take_along_axis(hits, choice[..., None], axis=3).squeeze(3)
    original = INDEX["width8"]
    base = returned[:, :, original]
    failed = ~hits[:, :, original, :8].any(2)
    possible = hits.any(3)
    scores = data["scores"]
    totals = dict(empty=int(failed.sum()), empty_by_seed=failed.sum(1).tolist(),
                  empty_layouts=int(failed.any(0).sum()), original_missed=int((~failed & ~base).sum()))
    result = {}
    for j, name in enumerate(METHODS):
        selected, take = returned[:, :, j], choice[:, :, j]
        added = failed & possible[:, :, j]
        row = dict(added=int(added.sum()), added_by_seed=added.sum(1).tolist(),
                   selected_on_empty=int((failed & selected).sum()),
                   returned_new_slot=int((take >= 8).sum()),
                   original_miss_repaired=int((selected & ~base & ~failed).sum()),
                   selected_success_displaced=int((~selected & base).sum()),
                   displaced_by_new_slot=int((~selected & base & (take >= 8)).sum()),
                   prefix_max_score_delta=float(np.abs(scores[:, :, j, :8]-scores[:, :, original, :8]).max()))
        if name in DRAFTS:
            edit = data["edits"][:, :, j]
            copy = data["borrowed"][:, :, j]
            missing = data["absent"][:, :, j]
            valid = hits[:, :, j, 8:] & failed[..., None]
            novel = data["first"][:, :, j, 8:] == np.arange(8, 12)
            winner = valid & (take[..., None] == np.arange(8, 12))
            categories = {"single_copy": (edit == 1) & (copy == edit),
                          "multi_copy": (edit > 1) & (copy == edit),
                          "single_other": (edit == 1) & (copy < edit),
                          "multi_other": (edit > 1) & (copy < edit),
                          "outside_first_four": missing > 0,
                          "uses_peer_and_other": (copy > 0) & (copy < edit)}
            detail = {k: dict(workers=int((valid & condition).sum()),
                              panels=int((valid & condition).any(2).sum()),
                              only_panels=int((added & ~(valid & ~condition).any(2)).sum()),
                              selected=int((winner & condition).sum()))
                      for k, condition in categories.items()}
            row.update(changed_workers=int((edit > 0).sum()), changed_cells=int(edit.sum()),
                       borrowed_cells=int(copy.sum()), absent_cells=int(missing.sum()),
                       distinct_new_answers=int(novel.sum()), valid_workers_on_empty=int(valid.sum()),
                       distinct_solutions_on_empty=int((valid & novel).sum()), on_empty=detail)
        result[name] = row
    pair = returned[:, :, INDEX["paired"]] & failed
    site = possible[:, :, [INDEX[m] for m in SITES]].any(2)
    private = possible[:, :, INDEX["private"]]
    all_rivals = site | private
    totals.update(paired_returns_unavailable_to_site=int((pair & ~site).sum()),
                  paired_returns_unavailable_to_private=int((pair & ~private).sum()),
                  paired_returns_unavailable_to_either=int((pair & ~all_rivals).sum()),
                  paired_only_availability=int((possible[:, :, 0] & failed & ~all_rivals).sum()),
                  private_or_site_only_availability=int((all_rivals & failed & ~possible[:, :, 0]).sum()))
    return dict(totals=totals, methods=result)


def clock_summary(row):
    t, peak = np.asarray(row["seconds"], float), np.asarray(row["extra_bytes"])
    require(t.shape == peak.shape == (REPS,) and np.isfinite(t).all() and (t > 0).all()
            and peak.dtype.kind in "iu" and (peak > 0).all(), "invalid timing or peak memory")
    return dict(mean_seconds=float(t.mean()), sd_seconds=float(t.std(ddof=1)),
                p95_batch_seconds=float(np.quantile(t, .95)), ms_per_layout=float(1000*t.mean()/EVAL_BATCH),
                layouts_per_second=float(EVAL_BATCH/t.mean()), peak_extra_bytes=int(peak.max()))


def timing(obj):
    """Choose one complete timing vector per width. Never take per-block minima."""
    table, ordinary = obj["timing"], obj["ordinary_timing"]
    require(set(table) == set(TIMED) and set(ordinary) == {"native", "nested"}
            and all(set(t) == set(WIDTH) for t in ordinary.values()), "missing timing control")
    standalone = {name: clock_summary(table[name]) for name in TIMED}
    raw = {kind: {m: clock_summary(t[m]) for m in WIDTH} for kind, t in ordinary.items()}
    require(ordinary["native"]["width8"] == ordinary["nested"]["width8"], "duplicate baseline timing")
    chosen = {}
    for name in WIDTH:
        quickest = min(r[name]["mean_seconds"] for r in raw.values())
        winner = [k for k in raw if table[name] == ordinary[k][name]]
        require(winner and np.isclose(standalone[name]["mean_seconds"], quickest, atol=1e-12, rtol=1e-12),
                "ordinary timing is not the faster complete implementation")
        chosen[name] = "shared" if name == "width8" else ("nested" if "nested" in winner else "native")
    paired_seconds = standalone["paired"]["mean_seconds"]
    eligible = [int(m[5:]) for m in WIDTH if standalone[m]["mean_seconds"] <= 1.05*paired_seconds]
    matched = max([8]+[int(m[5:]) for m in WIDTH if standalone[m]["mean_seconds"] <= paired_seconds])
    require(obj["eligible_widths"] == eligible and obj["matched_width"] == matched, "wrong cost controls")
    w = np.random.default_rng(27611).multinomial(REPS, np.full(REPS, 1./REPS), size=20000)
    totals = np.einsum("ab,bc->ac", w, np.stack([table[k]["seconds"] for k in TIMED], 1),
                       optimize=False)
    require(np.isfinite(totals).all() and (totals > 0).all(), "invalid timing resamples")
    speed = {}
    for i, method in enumerate(TIMED[1:], 1):
        lo, hi = np.quantile(totals[:, i]/totals[:, 0], (.025, .975))
        speed[method] = dict(speedup=standalone[method]["mean_seconds"]/paired_seconds,
                             low=float(lo), high=float(hi))
    return dict(standalone=standalone, ordinary=raw, implementation=chosen,
                paired_speedup_vs=speed, eligible_widths=eligible, matched_width=matched)


def passes(row, bound="low_pp"):
    return row[bound] is not None and row[bound] > 0 and min(row["by_seed_pp"]) > 0


def decide(metrics, clocks):
    strict = metrics["strict"]
    primary = strict["contrasts"]["paired-private"]
    accepted = passes(primary)
    tested = sorted({8}.union(*(set(c["eligible_widths"]) for c in clocks)))
    wins = {m: accepted and passes(strict["contrasts"]["paired-"+m], "low99_pp") for m in WIDTH}
    practical = all(wins["width"+str(k)] for k in tested)
    site_at_least_as_many = [m for m in SITES if
                             strict["availability"]["paired-"+m]["change_pp"] <= 0]
    return dict(primary=primary, primary_pass=accepted, required_widths=tested, width_wins=wins,
                practical_pass=practical, site_controls_matching_or_exceeding_coverage=site_at_least_as_many)


def validate_drift(d, panels):
    """Audit the simultaneous-width sensitivity cohort, separate from the primary."""
    n = len(panels["layout"])
    b = (n, 4, 12)
    specs = {"widths": ((4,), np.uint8), "scores": (b, np.float32), "first": (b, np.int16),
             "choice": (b[:2], np.uint8), "changed": (b, bool), "answer_changed": (b[:2], bool)}
    specs.update({k: (b, bool) for k in LABELS})
    require(set(d) == set(specs), "packing arrays")
    for k, (shape, dtype) in specs.items():
        require(d[k].shape == shape and d[k].dtype == dtype and np.isfinite(d[k]).all(),
                "invalid packing array "+k)
    require(np.array_equal(d["widths"], np.arange(9, 13)), "wrong simultaneous widths")
    old = {k: panels[k][:, -4:] for k in ("first", "choice", *LABELS)}
    new, orig = d["choice"], old["choice"]
    first = d["first"]
    slots = np.arange(12)
    eligible = slots < d["widths"][:, None]
    require(((0 <= first) & (first <= slots)).all()
            and np.array_equal(np.take_along_axis(first, first, 2), first), "packing duplicate map")
    require(not d["changed"][:, ~eligible].any() and not d["scores"][:, ~eligible].any()
            and not first[:, ~eligible].any(), "packing padding")
    winner = np.where((first == slots) & eligible, d["scores"], -np.inf).argmax(2)
    require(np.array_equal(winner, new), "packing winner")
    def take(v, idx):
        return np.take_along_axis(v, idx[..., None], 2).squeeze(2)
    delta = d["answer_changed"]
    same = ~d["changed"] & eligible
    require(not ((orig == new) & (delta != take(d["changed"], orig))).any()
            and not (take(same, orig) & (delta != (take(first, orig) != new))).any()
            and not (take(same, new) & (delta != (take(old["first"], new) != orig))).any(),
            "packing answer change contradicts unchanged nominees")
    # Earlier changed copies can move first indices while leaving two other
    # identical grids unchanged. Compare the equivalence relation, not the IDs.
    for j in range(12):
        before = old["first"] == old["first"][:, :, j:j+1]
        after = first == first[:, :, j:j+1]
        require(not ((before != after) & same & same[:, :, j:j+1]).any(),
                "changed identity between unaltered grids")
    for k in LABELS:
        require(np.array_equal(d[k], np.take_along_axis(d[k], first, 2))
                and not (same & (d[k] != old[k])).any()
                and not (~delta & (take(d[k], new) != take(old[k], orig))).any(),
                "changed grade without a grid change")
    require(not (d["exact"] & ~d["strict"]).any() and not (d["strict"] & ~d["shortest"]).any(),
            "inconsistent simultaneous flags")
    return d


def packing_sensitivity(data, packed):
    """Paired, descriptive only. No timing or decision gate depends on drift."""
    def counts(mask):
        return dict(total=int(mask.sum()), by_seed=mask.reshape(len(mask), -1).sum(1).tolist())
    out = {}
    for j, name in enumerate(WIDTH[1:]):
        k = INDEX[name]
        changed = packed["changed"][:, :, j]
        old, new = data["choice"][:, :, k], packed["choice"][:, :, j]
        row = dict(grids_per_solver=int((j+9)*changed.shape[1]), changed=counts(changed),
                   changed_originals=counts(changed[:, :, :8]), changed_additions=counts(changed[:, :, 8:]),
                   affected_panels=counts(changed.any(2)), changed_choice=counts(old != new),
                   changed_return=counts(packed["answer_changed"][:, :, j]))
        def pick(flags, idx):
            return np.take_along_axis(flags, idx[..., None], axis=2).squeeze(2)
        for label in LABELS:
            primary, alt = data[label][:, :, k], packed[label][:, :, j]
            main, simultaneous = pick(primary, old), pick(alt, new)
            row[label] = dict(simultaneous_selected=rates(simultaneous),
                              simultaneous_available=rates(alt.any(2)),
                              packed_minus_split_selected=compare(simultaneous, main),
                              packed_minus_split_available=compare(alt.any(2), primary.any(2)))
            if label == "strict":
                paired = pick(data[label][:, :, 0], data["choice"][:, :, 0])
                gap = compare(paired, simultaneous)
                row[label]["paired_minus_simultaneous"] = gap
                before = float(100*(paired.astype(float)-main).mean())
                row[label]["paired_minus_split_pp"] = before
                row[label]["direction_changed"] = bool(np.sign(before) != np.sign(gap["change_pp"]))
        out[name] = row
    return out


def evaluation_job(root, req, training_set):
    job, seed = req["job"], req["seed"]
    path = root/"jobs"/job
    if not path.exists():
        path = root/"jobs"/str(seed)/job
    device(path, seed)
    obj = read(path/"evaluation.json")
    fits = training_set["fits"][str(seed)]
    expected = {arm: {k: fits[arm][k] for k in ("job", "checkpoint", "config", "schedule")}
                for arm in ARMS}
    require(req["args"] == [fits[m]["job"] for m in ARMS] and obj["fits"] == expected
            and fits["paired"]["audit"] == fits["private"]["audit"], "wrong registered fits")
    require((obj["seed"], obj["n"], obj["batch"], obj["methods"]) ==
            (seed, N, EVAL_BATCH, list(METHODS)) and obj["code"] == evaluation_code()
            and obj["source"] == read(EVIDENCE/"fresh.json")["test"], "evaluation identity or protocol")
    require(0 < obj["seconds"] <= req["seconds"]+2, "evaluation time")
    seal = read(path/"sealed.json")
    require(seal == {k: obj[k] for k in ("private_sha", "choice_sha")}
            and digest(obj["private_sha"]) and obj["choice_sha"] == sha(path/"decisions.npz")
            and obj["groups_sha"] == sha(path/"groups.npz"), "sealed artifact receipts")
    if (path/"private.npz").exists():
        require(sha(path/"private.npz") == obj["private_sha"], "private grid digest")
    clocks = read(path/"timing.json")
    require(clocks == {k: obj[k] for k in ("timing", "ordinary_timing", "matched_width",
                                          "eligible_widths")}, "timing receipt changed")
    stats = timing(clocks)
    arrays = checked_arrays(path)
    require(obj["drift_sha"] == sha(path/"drift.npz"), "changed packing diagnostics")
    with np.load(path/"drift.npz", allow_pickle=False) as archive:
        drift = validate_drift(dict(archive), arrays)
    detail = dict(job=job, seed=seed, seconds=obj["seconds"], choice_sha=obj["choice_sha"],
                  private_sha=obj["private_sha"], groups_sha=obj["groups_sha"], drift_sha=obj["drift_sha"])
    return arrays, stats, detail, drift


def analyze(arrays, clocks, diagnostics=None):
    require(len(arrays) == len(clocks) == len(SEEDS), "missing seed")
    data = {k: np.stack([a[k] for a in arrays]) for k in arrays[0]}
    metrics = {k: outcome(data, k) for k in LABELS}
    gates = decide(metrics, clocks)
    result = dict(**gates, metrics=metrics, mechanics=mechanics(data), timing=clocks)
    if diagnostics is not None:
        require(len(diagnostics) == len(SEEDS), "missing packing cohort")
        packed = {k: np.stack([d[k] for d in diagnostics]) for k in diagnostics[0] if k != "widths"}
        result["packing_sensitivity"] = packing_sensitivity(data, packed)
    return result


def report(root=EVIDENCE):
    fitted_runs = training(root)
    require(fitted_runs["complete"], "finish all fits before evaluation")
    evaluation = root/"eval"
    records, costs = ledger(evaluation, scoring=True)
    require(not costs["pending"] and sorted(r["seed"] for r in records.values()) == list(SEEDS),
            "require exactly one successful evaluation per seed")
    fresh = read(root/"fresh.json")["test"]
    require(fresh["sha256"] == TEST and fresh["rows"] == N and fresh["seed"] == 8057631
            and fresh["excludes"] == 250904 and sha(root/"fresh.json") == sha(EVIDENCE/"fresh.json"),
            "wrong layout table")
    rows = {r["seed"]: evaluation_job(evaluation, r, fitted_runs) for r in records.values()}
    arrays, clocks, jobs, diagnostics = zip(*(rows[s] for s in SEEDS), strict=True)
    return dict(**analyze(arrays, clocks, diagnostics), methods=METHODS, solvers=SEEDS, jobs=jobs, layouts=N,
                test_sha=TEST, evaluation_lock_sha=sha(HERE/"EVALUATION.md"),
                training=fitted_runs, evaluation_accounting=costs,
                total_gpu_seconds=costs["elapsed_gpu_seconds"]+fitted_runs["accounting"]["elapsed_gpu_seconds"],
                notes=[
                    "Each system deploys one seed-matched reader. Each fit sees the same 16,384 layouts.",
                    "95% percentile bounds resample whole paired layouts 20,000 times at fixed fits. Null bounds cannot pass.",
                    "Width win gates use 99% intervals only after the paired versus private primary endpoint succeeds.",
                    "Cost eligibility uses the faster complete implementation per width at 1.05 times paired mean on either solver.",
                    "Paired speedup divides reference time by paired time over 12 matched blocks, conditional on that implementation.",
                    "Width accuracy keeps the first eight exact by executing four extra lanes separately. Timing uses simultaneous execution.",
                    "Packing sensitivity compares simultaneous and split execution with common draws. It is descriptive and cannot change gates.",
                    "A width above 12 or unsampled timing budget remains unresolved. Memory is incremental allocated bytes.",
                    "Other contrasts are descriptive. Failure-conditioned diagnostics count panels and can overlap across fits.",
                    "Empty means all eight originals failed strict scoring. Mechanism counts use the original cycle even under intervention.",
                    "Outside first four describes a successful draft's actual symbols. A different correct solution could be supported.",
                    "The only_panels field counts panels where all successful drafts belong to that category.",
                    "Distinct new answers excludes original grids and later copies. Width padding repeats the first grid and cannot win.",
                    "Site comparisons are diagnostic. Equal or higher site coverage weakens an interpretation based on learned coordination."
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--training-only", action="store_true")
    args = parser.parse_args()
    result = training(args.evidence) if args.training_only else report(args.evidence)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False, sort_keys=True)+"\n")
    if args.training_only:
        print("all training accepted", result["complete"], result["accounting"])
    else:
        print("paired minus private", result["primary"], "pass", result["primary_pass"])
        print("required widths", result["required_widths"], "practical", result["practical_pass"])
