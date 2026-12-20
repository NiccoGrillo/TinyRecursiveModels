"""Audit the immutable first 300 updates, without loading a model or test set."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .objective import COUNT_NAMES
from .schedule import STEPS, TRAIN, PACK, plan

HERE = Path(__file__).resolve().parent
EXPECTED = {17: "9643692", 53: "9648455"}
STAGES = (1, 10, 100, 200, 250, 300)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def current_sources():
    paths = [HERE / name for name in ("LOCK.md", "branches.py", "proposal.py", "feedback.py",
             "objective.py", "schedule.py", "audit.py", "train.py", "run.slurm")]
    paths.extend([HERE / "evidence/validation.json", HERE.parent / "prefix_memory/io_utils.py",
                  HERE.parent / "alternative_descent/backbone.py"])
    return {f.name: sha(f) for f in paths}


def schedule(seed):
    exposure = {}
    counts = np.zeros((3, 4), dtype=int)
    draws = 0
    for step, k, t, ids in plan(seed, STAGES[-1]):
        if t == 1:
            draws += len(ids)
        counts[k.bit_length()-2, t-1] += len(ids)
        if step in STAGES:
            exposure[step] = (draws, counts.copy())
            counts.fill(0)
    return exposure


def trace(rows, seed):
    check(tuple(r["step"] for r in rows) == STAGES, "missing or duplicated log step")
    expected = schedule(seed)
    sums = np.zeros(len(COUNT_NAMES), dtype=int)
    fields = ("loss", "released", "gate_bce", "replacement", "decision", "strength",
              "accept_probability", "native_miss", "grad", "seconds")
    previous, timer = 0, 0.
    for row in rows:
        t = row["step"]
        draws, counts = expected[t]
        check((row["draws"], row["updates"]) == (draws, t-previous), "episode accounting")
        check(row["descents"] == t*PACK*42 and row["shadow_descents"] == t*(PACK//2)*12
              and row["scores"] == t*(PACK+PACK//2), "work accounting")
        check(np.isfinite([row[x] for x in fields]).all() and row["grad"] > 0
              and row["seconds"] > timer and row["peak_bytes"] > 0, "progress or gradient")
        strata = np.asarray(row["strata"])
        check(strata.shape == (*counts.shape, len(COUNT_NAMES)) and (strata >= 0).all(),
              "invalid counters")
        f = {name: strata[..., i] for i, name in enumerate(COUNT_NAMES)}
        check(np.array_equal(f["layouts"], counts) and
              np.array_equal(f["decisions"], counts * np.array([1, 2, 4])[:, None]),
              "schedule mismatch")
        check(np.array_equal(f["policy_selected"] - f["untreated_selected"],
                             f["rescued"] - f["displaced"]), "unbalanced changes")
        check(np.array_equal(f["policy_available"] - (counts - f["all_untreated_miss"]),
                             f["added"] - f["lost"]), "availability accounting")
        check((f["policy_selected"] <= f["policy_available"]).all()
              and (f["take"] <= f["decisions"]).all(), "impossible record")
        sums += strata.sum((0, 1))
        previous, timer = t, row["seconds"]
    dev = rows[-2]["dev"]
    check(all(0 <= v <= 1 for v in dev.values()) and dev["reference"] <= dev["selected"]
          <= dev["any"] and max(dev["native"], dev["challenger"]) <= dev["any"],
          "development accounting")
    # Use the first uninterrupted 100-update span after initialization. The 250
    # development read is excluded. End-to-end projections also include overhead.
    span = (rows[3]["seconds"] - rows[2]["seconds"])/100
    return dict(dev=dev, counters=dict(zip(COUNT_NAMES, sums.tolist())), seconds_100_to_200_per_step=span,
                hours_at_steady_rate=span*STEPS/3600, hours_at_startup_rate=timer*STEPS/300/3600,
                peak_bytes=rows[-1]["peak_bytes"], last_loss=rows[-1]["loss"], grad=rows[-1]["grad"])


def report(root):
    manifest = read(root / "validation.json")
    check(manifest["train"]["rows"] == TRAIN, "training size")
    code = current_sources()
    runs, matches = {}, {}
    for line in (root / "jobs.txt").read_text().splitlines():
        job, _, minutes, action, *args = line.split()
        if action != "train":
            continue
        arm, seed, audit = args
        seed = int(seed)
        folder = root / "jobs" / job
        cfg, env = read(folder / "config.json"), read(folder / "environment.json")
        passed = read(folder.parent / audit / "audit.json")
        check(passed["status"] == "pass" and cfg["code"] == passed["code"] == code,
              "training sources differ from preflight")
        check(cfg["train"] == manifest["train"]["sha256"] and cfg["dev"] == manifest["dev"]["sha256"]
              and cfg["strata"] == list(COUNT_NAMES), "input digests or counter version")
        check((cfg["arm"], cfg["seed"], cfg["audit"], cfg["steps"], cfg["pack"]) ==
              (arm, seed, audit, STEPS, PACK) and "GH200" in env["gpu"]
              and env["seed"] == seed and int(minutes) <= 540, "launch identity")
        fit, digest = cfg["seed_fit"]
        base = HERE.parent / "prefix_memory/evidence/jobs" / fit / "done.json"
        check(fit == EXPECTED[seed] and read(base)["ema_sha"] == digest, "base identity")
        record = read(folder / "launch.json")
        check(record["job"] == job and len(bytes.fromhex(record["ema_250_sha"])) == 32
              and record["ema_250_bytes"] > 0, "checkpoint receipt")
        result = trace(record["rows"], seed)
        signature = (result["dev"]["native"], result["counters"]["anchor_miss"],
                     {k: v for k, v in cfg.items() if k != "arm"})
        check(matches.setdefault(seed, signature) == signature, "paired anchor or config drift")
        name = f"{arm}_{seed}"
        check(name not in runs, "duplicate training")
        runs[name] = dict(job=job, **result)
    check(set(runs) == {f"{arm}_{seed}" for arm in ("peer", "temporal") for seed in EXPECTED},
          "incomplete trial")
    return runs


if __name__ == "__main__":
    print(json.dumps(report(HERE / "evidence"), indent=2, allow_nan=False))
