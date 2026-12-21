"""Validate complete budget1 fits and report their diagnostics without scoring."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..answer_revision import report as old
from ..answer_revision.report import ARMS, BATCH, CACHE, METRICS, SEEDS
from ..recovery_generator.recovery_report import device, digest, read, require, sha
from .stage import BASE_SHA, CHECKS, HERE, PACKAGE_SHA, STEPS, originals, package

EVIDENCE = HERE/"evidence"
PENDING = {"PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED"}
FAILED = {"FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY",
          "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED", "SPECIAL_EXIT"}


def ledger(root):
    """Charge each single-GPU reservation once. Never open an unfinished job."""
    with (root/"allocation.psv").open(newline="") as src:
        entries = list(csv.DictReader(src, delimiter="|"))
    raw = {e["JobIDRaw"]: e for e in entries}
    require(len(raw) == len(entries), "duplicate accounting job")
    accepted, pending, failed = {}, [], []
    total = 0
    for line in (root/"jobs.txt").read_text().splitlines():
        if not line.strip():
            continue
        job, tag, minutes, task, solver, cache = line.split()
        seed = int(solver)
        require(job.isdecimal() and job in raw and tag == "budget1" and minutes == "60"
                and task == "both" and CACHE.get(seed) == cache, "invalid training request")
        row = raw.pop(job)
        state, seconds = row["State"].split()[0].rstrip("+"), int(row["ElapsedRaw"])
        require(row["TimelimitRaw"] == minutes and 0 <= seconds <= 3660, "job limit or elapsed time")
        if seconds > 0 and state not in PENDING:
            require("gres/gpu=1" in row["AllocTRES"].split(","), "unverified GPU count")
        total += seconds
        req = dict(job=job, seed=seed, cache=cache, seconds=seconds,
                   state=row["State"], exit_code=row["ExitCode"])
        if state in PENDING:
            pending.append(req)
        elif state in FAILED:
            failed.append(req)
        else:
            require(state == "COMPLETED" and row["ExitCode"] == "0:0" and seconds > 0
                    and seed not in accepted, "invalid or duplicate completed training job")
            accepted[seed] = req
    require(not raw, "unlisted allocation")
    return accepted, dict(elapsed_gpu_seconds=total, failed=failed, pending=pending,
                          completed_seconds={r["job"]: r["seconds"] for r in accepted.values()})


def audit(path, seed, code, prior):
    device(path, seed)
    d = read(path/"audit.json")
    identity, groups, dev = old.provenance(seed)
    identity["code"] = code
    require(d["status"] == "pass" and d["identity"] == identity and d["train_groups"] == groups
            and d["parameters"] == old.PARAMETERS and d["peak_bytes"] > 0
            and d["diagnostic_ids"] == prior["diagnostic_ids"], "preflight identity or diagnostics")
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
        old.check_update(row, row["arm"])
        require(np.isfinite(row["seconds"]) and row["seconds"] > 0, "preflight timing")
    elapsed = sum(r["seconds"] for r in d["timing"][2:])/8
    require(np.isclose(d["seconds"], elapsed) and np.isclose(d["estimated_update_hours"], elapsed*STEPS/3600),
            "preflight time estimates")
    old.events(d["probe"]["reserved"], 128, 128, "paired")
    old.events(d["probe"]["dev"], dev["none"], dev["mixed"], "paired")
    return d, dev


def logs(path):
    return [json.loads(v) for v in (path/"train.jsonl").read_text().splitlines()]


def exposures(rows):
    return [(v["step"], v["unique"], v["max_reuse"], v["target_rate"]) for v in rows]


def fitted(path, request, arm, preflight, audit_sha, dev, short):
    seed, job = request["seed"], request["job"]
    device(path, seed)
    short_path = old.EVIDENCE/"jobs"/short["job"]
    expected = read(short_path/"config.json")
    expected.update(identity=preflight["identity"], steps=STEPS, audit=job, audit_sha=audit_sha)
    cfg, done = read(path/"config.json"), read(path/"done.json")
    require(cfg == expected and (done["arm"], done["seed"], done["steps"], done["config"])
            == (arm, seed, STEPS, cfg), "fit configuration mismatch")
    require(done["prefix_sha"] == short["schedule"] and digest(done["schedule_sha"])
            and done["schedule_sha"] != done["prefix_sha"], "mismatched schedule prefix")
    require(digest(done["ema_sha"]) and done["ema_sha"] != short["checkpoint"], "invalid long EMA")
    for file in path.glob("ema_*.pt"):
        require(file.name == "ema_16000.pt" and sha(file) == done["ema_sha"], "wrong final EMA")
    rows = logs(path)
    require([v["step"] for v in rows] == sorted([1, 10, 250, *range(100, STEPS+1, 100)]),
            "missing training iterations")
    trace = exposures(rows)
    previous = exposures(logs(short_path))
    require(trace[:len(previous)] == previous, "different early exposures or training targets")
    prev, unique, reuse, seconds, peak = 0, 0, 0, 0, 0
    checks = {}
    for row in rows:
        t = row["step"]
        require(row["updates"] == t-prev and row["draws"] == t*BATCH
                and max(1, unique) <= row["unique"] <= min(unique+(t-prev)*BATCH, 40960)
                and max(1, reuse) <= row["max_reuse"] <= reuse+(t-prev)*BATCH
                and row["unique"]*row["max_reuse"] >= t*BATCH and row["seconds"] >= seconds
                and row["peak_bytes"] >= max(1, peak), "fit accounting")
        old.check_update(row, arm)
        if t in CHECKS:
            checks[str(t)] = dict(training_window={k: row[k] for k in ("updates", *METRICS)})
            for k, empty, mixed in (("dev", dev["none"], dev["mixed"]), ("reserved", 128, 128)):
                require(row[k] == done["development"][str(t)][k], "diagnostics changed")
                checks[str(t)][k] = old.events(row[k], empty, mixed, arm)
        else:
            require("dev" not in row and "reserved" not in row, "unregistered evaluation step")
        prev, unique, reuse, seconds, peak = t, row["unique"], row["max_reuse"], row["seconds"], row["peak_bytes"]
    require(done["unique"] == unique and set(done["development"]) == set(checks)
            and max(.001, seconds-.001) <= done["seconds"] <= request["seconds"]+2, "fit completion")
    fit = dict(job=job, config=sha(path/"config.json"), done=sha(path/"done.json"),
               log=sha(path/"train.jsonl"), checkpoint=done["ema_sha"], schedule=done["schedule_sha"],
               prefix=done["prefix_sha"], audit=job, audit_sha=audit_sha, unique=unique, draws=STEPS*BATCH,
               max_reuse=reuse, seconds=done["seconds"], peak_bytes=peak, checks=checks)
    return fit, trace


def training(root=EVIDENCE, complete=True):
    """Check all four fits from local receipts. No test or evaluation files are needed."""
    root = Path(root)
    records, costs = ledger(root)
    finished = set(records) == set(SEEDS) and not costs["pending"]
    require(finished or not complete, "incomplete training")
    pinned = originals()
    manifest, code = package()
    audits, fits = {}, {}
    for seed, request in records.items():
        key, job = str(seed), request["job"]
        top = root/"jobs"/job
        require((top/"code.txt").read_bytes() == manifest, "unregistered training source")
        prior = read(old.EVIDENCE/"jobs"/pinned[key]["paired"]["job"]/"config.json")
        path = top/"audit"/job
        preflight, dev = audit(path, seed, code, prior)
        audit_sha = sha(path/"audit.json")
        audits[job] = dict(seed=seed, sha=audit_sha, parameters=preflight["parameters"],
                           groups=preflight["train_groups"], parity=preflight["replay"],
                           gradients=preflight["gradients"], seconds_per_update=preflight["seconds"],
                           peak_bytes=preflight["peak_bytes"])
        fits[key], draws = {}, {}
        for arm in ARMS:
            fits[key][arm], draws[arm] = fitted(top/arm/job, request, arm, preflight,
                                                audit_sha, dev, pinned[key][arm])
        require(draws["paired"] == draws["private"] and len({f["schedule"] for f in fits[key].values()}) == 1,
                "arm schedules, targets or exposures differ")
        require(sum(f["seconds"] for f in fits[key].values()) <= request["seconds"]+2,
                "fit duration exceeds reservation")
    return dict(complete=finished, originals=pinned, fits=fits, accounting=costs, audits=audits,
                packages={"revise1": BASE_SHA, "budget1": PACKAGE_SHA},
                notes=["Only the two final 8,000 and two final 16,000 EMAs per solver are eligible.",
                       "Diagnostic checks use four starts plus four revisions. Deployment uses eight plus four.",
                       "Training time is charged once per reservation including preflight and both arms."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=EVIDENCE)
    parser.add_argument("--partial", action="store_true", help="allow incomplete accounting, exclude partial jobs")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = training(args.root, complete=not args.partial)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(text+"\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
