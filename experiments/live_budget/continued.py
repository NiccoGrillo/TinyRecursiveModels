"""Report the preregistered main cohort independently of the transfer job."""
import argparse
import csv
import json
from pathlib import Path

from ..conditional_paths.checks import require
from .report import EVIDENCE, FIT, N, TABLE, code, evaluate, load, read


def main_cohort():
    meta = read(EVIDENCE/"fresh.json")["test"]
    require((meta["rows"], meta["sha256"], meta["seed"], meta["excludes"]) ==
            (N, TABLE, 8051631, 185368), "test split")
    with (EVIDENCE/"allocation.psv").open(newline="") as src:
        entries = list(csv.DictReader(src, delimiter="|"))
    records = {e["JobIDRaw"]: e for e in entries}
    require(len(entries) == len(records), "duplicate accounting record")
    selected = {}
    for line in (EVIDENCE/"jobs.txt").read_text().splitlines():
        job, _, limit, stage, fit, seed = line.split()
        record = records.pop(job)
        require(stage == "live" and fit == FIT and int(limit) == int(record["TimelimitRaw"])
                and int(limit) <= 540, "job identity")
        if seed == "released":
            continue
        require(seed in ("17", "53") and int(seed) not in selected and
                record["State"] == "COMPLETED" and record["ExitCode"] == "0:0" and
                "gres/gpu=1" in record["AllocTRES"].split(","), "main execution")
        elapsed = int(record["ElapsedRaw"])
        require(0 < elapsed <= int(limit)*60 + 60, "elapsed")
        selected[int(seed)] = (job, elapsed)
    require(not records and set(selected) == {17, 53}, "main cohort membership")
    arrays, times = [], []
    for seed in (17, 53):
        arr, obj = load(seed, *selected[seed], code())
        arrays.append(arr)
        times.append(obj["timing"])
    return evaluate((17, 53), arrays, times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(main_cohort(), indent=2, allow_nan=False, sort_keys=True)+"\n")
