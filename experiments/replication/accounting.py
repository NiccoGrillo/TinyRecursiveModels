"""Reconcile allocated GPU time for the decision campaign and its replications."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

HERE = Path(__file__).parent
STUDIES = ("live_budget", "grid_reader", "marginal_value", "paired_generation",
           "replication", "recovery_generator", "family_transfer", "allocation_frontier", "answer_revision",
           "native_comparison", "revision_budget", "source_diversity")


def audit(records):
    events = []
    actual = open_seconds = completed = 0
    active, failed = [], []
    for job, (study, r, minutes) in records.items():
        limit = int(r["TimelimitRaw"])
        elapsed = int(r["ElapsedRaw"])
        if not (0 < minutes == limit <= 600 and 0 <= elapsed <= limit*60):
            raise ValueError(f"{job} time or cap mismatch")
        start = r["Start"]
        state = r["State"].split()[0]
        if state != "PENDING":
            if "gres/gpu=1" not in r["AllocTRES"].split(","):
                raise ValueError(f"{job} must use a single GPU")
            events.append((datetime.fromisoformat(start), 1))
        actual += elapsed
        if state in ("PENDING", "RUNNING", "COMPLETING", "CONFIGURING"):
            open_seconds += limit*60-elapsed
            active.append(job)
        else:
            events.append((datetime.fromisoformat(r["End"]), -1))
            if state == "COMPLETED" and r["ExitCode"] == "0:0":
                completed += 1
            else:
                failed.append(job)
    concurrent = peak = 0
    for _, change in sorted(events):
        concurrent += change
        peak = max(peak, concurrent)
    if peak>5 or len(active)>5:
        raise ValueError("concurrency ceiling exceeded")
    return dict(job_count=len(records), completed=completed, active=active, failed=failed,
                elapsed_gpu_seconds=actual, open_reservation_seconds=open_seconds, peak_running=peak)


def report(base=HERE.parent):
    records, by_study = {}, {}
    for study in STUDIES:
        root = base/study/"evidence"
        for folder in (root, root/"eval"):
            if not (folder/"jobs.txt").exists():
                continue
            label = str(folder.relative_to(base))
            with (folder/"allocation.psv").open() as f:
                rows = list(csv.DictReader(f, delimiter="|"))
            requested = {}
            for line in (folder/"jobs.txt").read_text().splitlines():
                job, _, minutes, *_ = line.split()
                if job in records or job in requested:
                    raise ValueError("duplicate job")
                requested[job] = int(minutes)
            group = {}
            for r in rows:
                job = r["JobIDRaw"]
                group[job] = (label, r, requested.pop(job))
            if requested:
                raise ValueError("missing accounting")
            by_study[label] = audit(group)
            records.update(group)
    return dict(total=audit(records), groups=by_study, rules=[
        "Scope starts with the 20 December decision campaign, including caches, audits and failed jobs.",
        "One GPU per job. Active jobs include pending requests at snapshot time.",
        "Peak running uses allocation intervals. Submitters separately check all queued user jobs before sbatch.",
        "Remaining reservations are upper bounds for open jobs only. No cumulative GPU-hour ceiling."
    ])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(report(), indent=2)+"\n")
