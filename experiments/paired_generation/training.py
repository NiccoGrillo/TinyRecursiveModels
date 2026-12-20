"""Audit the fixed first-generation training stream separately from the fresh test."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from .pg_report import digest, require, HERE


EVIDENCE = HERE/"evidence"
JOBS = EVIDENCE/"jobs"
ARMS = {"paired": "9703861", "single": "9703863", "none": "9707339"}
SOURCES = {17: ("9702898", "9703127"), 53: ("9702899", "9703277")}
CHECKS = (250, 2000, 4000, 6000, 8000)


def read(path):
    return json.loads(path.read_text())


def verify_counts(c, n):
    require(c["layouts"] == n and all(type(v) is int and v >= 0 for v in c.values()), "event count")
    for start, end, added, lost in [
        ("base_available", "available", "added", "lost"),
        ("base_selected", "selected", "rescued", "harmed"),
        ("shadow_hits", "challenger_hits", "challenger_wins", "challenger_losses"),
    ]:
        size = n if end != "challenger_hits" else 4*n
        require(c[start]+c[added] == c[end]+c[lost] <= size and c[start] >= c[lost], "invalid switches")
    require(c["challenger_wins"]+c["challenger_losses"] <= c["changed_challengers"] <= 4*n and
            c["base_selected"] <= c["base_available"] and c["selected"] <= c["available"] and
            c["available"] == c["source_available"]+c["new_from_failed_sources"] and
            c["source_available"] <= c["base_available"], "inconsistent rescue counts")


def aggregate(rows):
    tally = Counter()
    for r in rows:
        tally.update(r["events"])
    n = sum(r["updates"] for r in rows)
    verify_counts(tally, 4*n)
    def mean(k):
        return sum(r["updates"]*r[k] for r in rows)/n
    return dict(events=dict(tally), updates=n, actions=[sum(r["actions"][i] for r in rows) for i in range(4)],
                entropy_nats=mean("entropy"), mean_credit_fraction=mean("positive_credit")+mean("negative_credit"),
                endpoint=mean("endpoint"), rms=mean("postcast_rms"))


def audit(seed, arm):
    cache, preflight = SOURCES[seed]
    job = ARMS[arm]
    root = JOBS/job/str(seed)/job
    cfg = read(root/"config.json")
    done = read(root/"done.json")
    audit_path = JOBS/preflight/"audit.json"
    a = read(audit_path)
    bank = JOBS/cache/"done.json"
    ready = JOBS/cache/"ready.json"
    code = {}
    manifest = HERE.parent/"decision_campaign/packages/pairfit1.sha256"
    for line in manifest.read_text().splitlines():
        sha, name = line.split()
        if name not in ("queue.sh", "decision.slurm"):
            code[name] = sha
    ident = cfg["identity"]
    require(ident == a["identity"] and a["status"] == "pass" and ident["code"] == code and
            ident["source"] == read(bank)["config"] and ident["bank"] == cache and
            ident["ready"] == digest(ready) and read(bank)["files"][0] == read(ready)["files"][0], "audit mismatch")
    require(cfg == dict(identity=ident, solver_seed=seed, arm=arm, audit=preflight, audit_sha=digest(audit_path),
                        cache_sha=digest(bank), parameters=247371, steps=8000, batch=4, ema=.995, peak_lr=.00035,
                        warmup=400, actions=4, sources=4, radius=.6), "wrong settings")
    require(done["config"] == cfg and done["arm"] == arm and done["seed"] == seed and done["steps"] == 8000
            and len(bytes.fromhex(done["ema_sha"])) == len(bytes.fromhex(done["schedule_sha"])) == 32 and
            "GH200" in read(root/"environment.json")["gpu"], "fit provenance")
    log = root/"train.jsonl"
    if (root/"progress.jsonl").exists():
        require(log.read_bytes().startswith((root/"progress.jsonl").read_bytes()), "partial snapshot changed")
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    require([r["step"] for r in rows] == sorted([1, 10, 250, *range(100, 8001, 100)]), "update schedule")
    prev, seconds = 0, 0
    for r in rows:
        n = r["step"]-prev
        require(r["updates"] == n and r["draws"] == 4*r["step"] and sum(r["actions"]) == 16*n and
                0 <= r["entropy"] <= math.log(4)+1e-5 and abs(r["postcast_rms"]-.60)<.001 and
                r["candidate_descents"] == r["untreated_descents"] == r["graded_replays"] == 672*r["step"] and
                seconds < r["seconds"] <= done["seconds"] and r["grad_norm"]>0, "invalid telemetry")
        verify_counts(r["events"], 4*n)
        if r["step"] in CHECKS:
            verify_counts(r["dev"], 256)
        prev, seconds = r["step"], r["seconds"]
    require({str(r["step"]): r["dev"] for r in rows if "dev" in r} == done["development"]
            and sorted(map(int, done["development"])) == list(CHECKS), "development schedule")
    return dict(job=job, seed=seed, arm=arm, schedule=done["schedule_sha"], checkpoint=done["ema_sha"],
                log=digest(log), seconds=done["seconds"], peak_bytes=max(r["peak_bytes"] for r in rows),
                per_stream_descents=rows[-1]["candidate_descents"], all_updates=aggregate(rows),
                final_quarter=aggregate([r for r in rows if r["step"]>6000]), dev=done["development"]["8000"])


def report(partial=False):
    fits = []
    missing = []
    for seed in SOURCES:
        for arm, job in ARMS.items():
            if partial and not (JOBS/job/str(seed)/job/"done.json").is_file():
                missing.append([seed, arm])
            else:
                fits.append(audit(seed, arm))
        require(len({f["schedule"] for f in fits if f["seed"] == seed})<=1, "training draws differ by arm")
    require(fits and len({f["checkpoint"] for f in fits}) == len(fits), "missing or repeated final EMA")
    return dict(fits=fits, missing=missing, notes=[
        "Training events include sampled actions and repeated, oversampled failures. No generalization inference.",
        "Final EMA development comparisons each reuse the same 256 layouts and matched ordinary attempts.",
        "Credit fraction counts individual replacements with a nonzero change in the training utility.",
        "Per-stream counts apply separately to learned and ordinary forward passes and the derivative replay."
    ])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    args.out.write_text(json.dumps(report(args.partial), indent=2, allow_nan=False)+"\n")
