"""Offline C6 evaluation after closing and verifying all prediction shards.

python -B -m experiments.cooperative.c6_score CASES --fresh-sha HASH \
    --training-root ROOT --run JOBDIR SEAL_SHA [--run JOBDIR SEAL_SHA ...] \
    --out REPORT.json

CASES contains fresh.json, questions.bin and the local withheld test.csv.
Mirror ROOT/jobs/JOB/{done.json,code.txt} for each miner and fit. Include
config.json and bank.json for each fit. Only aggregate outputs are exported.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from . import c5_analysis, c5_score as c5, c6_fresh as fresh, c6_pool as pool
from .c5_score import (BATCH, L, READER, RELEASE, RETRY, SEED, SENSITIVITY, SOURCE,
                       TIMED, TIMING, TOKENS, digest, read, require, sha)
from ..maze_transfer import validate as audit
from ..robustness import maze_generate as maze


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
TRAINED = ("full", "private", "ungated")
METHODS = (*TRAINED, "release", "retry", *SENSITIVITY, "all_adapted")
SEQUENCE = ("release", "private", "ungated")


def stage(prefix, checksum=None, code=None):
    """Match the archived release, independent of the current working tree."""
    for path in sorted(EVIDENCE.glob(prefix+"[0-9]*.sha256")):
        if checksum is not None and digest(path) != checksum:
            continue
        rows = [line.split() for line in path.read_text().splitlines()]
        files = {name: h for h, name in rows}
        python = {k: v for k, v in files.items() if k.endswith(".py")}
        if code is not None and python != code:
            continue
        locks = ["C6_MINE.md"] + (["C6_LOCK.md"] if prefix != "m" else [])
        require(len(files) == len(rows) and all(sha(s) for s in files.values())
                and files["generate.cpp"] == pool.SOURCE
                and all(files[name] == digest(HERE/name) for name in locks), "wrong C6 protocol")
        return python
    raise ValueError(f"unregistered {prefix} stage")


def verify_bank(bank, jobs, root, train_code):
    training = EVIDENCE/"c6_training.json"
    tables = read(training)
    require(bank["training_sha"] == digest(training) and tables["d4_disjoint"] is True
            and tables["previous"]["layouts"] == pool.PREVIOUS
            and tables["previous"]["generator"] == pool.SOURCE and tables["previous"]["c5"] == pool.C5
            and len(tables["tables"]) == pool.SHARDS
            and bank["source"] == SOURCE and bank["private"] == RETRY
            and len(jobs) == len(set(jobs)) == len(bank["shards"]) == pool.SHARDS
            and [sh["job"] for sh in bank["shards"]] == jobs
            and all(j.isdecimal() for j in jobs), "invalid mining inputs")
    miner = stage("m", checksum=bank["code"])
    require(miner.items() <= train_code.items(), "mining dependencies changed")
    require(len({shard["input_sha"] for shard in bank["shards"]}) == pool.SHARDS,
            "duplicate training shard")
    for i, shard in enumerate(bank["shards"]):
        table = tables["tables"][f"train-{i}"]
        folder = root/"jobs"/shard["job"]
        done = read(folder/"done.json")
        require(digest(folder/"done.json") == shard["done_sha"]
                and digest(folder/"code.txt") == bank["code"] == shard["code"]
                and all(done[k] == v for k, v in shard.items() if k != "done_sha")
                and done["seed"] == SEED and done["source"] == SOURCE and done["private"] == RETRY
                and done["seconds"] > 0 and shard["shard"] == i and sha(shard["sha256"])
                and sha(shard["progress_sha"]) and shard["manifest_sha"] == table["manifest_sha"]
                and shard["input_sha"] == table["encoded_sha256"]
                and shard["rows"] == table["rows"] == pool.ROWS
                and table["seed"] == pool.OFFSET + i and table["excludes"] == pool.PREVIOUS + i*pool.ROWS
                and 0 <= shard["misses"] <= shard["original_failed"] <= shard["retried"] <= pool.ROWS
                and 0 <= shard["covered"] <= shard["controls"] == pool.ROWS//256,
                "mining receipt mismatch")
    require(bank["retained"] == bank["misses"] + bank["covered"]
            and all(bank[k] == sum(s[k] for s in bank["shards"])
                    for k in ("rows", "original_failed", "misses", "covered")), "mining totals")


def verify_models(models, code, root):
    fits = models["fits"]
    require(models == dict(fits=fits, source_solver=SOURCE, retry_solver=RETRY,
                           release=RELEASE, reader=READER) and set(fits) == set(TRAINED)
            and len({f["job"] for f in fits.values()}) == len(TRAINED)
            and len({f["checkpoint"] for f in fits.values()}) == len(TRAINED),
            "unexpected solver, reader or specialist fits")
    stage("v", code=code)
    train_code = dict(code)
    del train_code["c6_evaluate.py"]
    shared = None
    for arm, fit in fits.items():
        require(set(fit) == {"job", "step", "checkpoint", "code", "done", "gain"}
                and fit["job"].isdecimal() and fit["step"] == 3600 and sha(fit["checkpoint"])
                and fit["gain"] in [2.**i for i in range(-10, 4)], "invalid final specialist")
        folder = root / "jobs" / fit["job"]
        done, cfg = read(folder/"done.json"), read(folder/"config.json")
        require(digest(folder/"done.json") == fit["done"] and digest(folder/"config.json") == done["config"]
                and digest(folder/"code.txt") == fit["code"] == cfg["code"] == done["code"]
                and done["job"] == fit["job"] and done["step"] == cfg["steps"] == fit["step"]
                and done["seed"] == cfg["seed"] == SEED and done["arm"] == cfg["arm"] == arm
                and done["gain"] == cfg["gain"] == fit["gain"] and done["sha256"] == fit["checkpoint"]
                and done["bank"] == cfg["bank"] and done["bank_sha"] == cfg["bank_sha"]
                and digest(folder/"bank.json") == cfg["bank_sha"] and sha(cfg["bank_sha"])
                and cfg["training_sha"] == digest(EVIDENCE/"c6_training.json")
                and cfg["release"] == RELEASE and cfg["ema"] == .995 and cfg["batch"] == 8
                and cfg["peak_rate"] == .00035 and sha(cfg["initial"]), "fit receipt mismatch")
        stage("t", checksum=fit["code"], code=train_code)
        common = {k: v for k, v in cfg.items() if k != "arm"}
        require(shared is None or shared == common, "unmatched training conditions")
        shared = common
    bank = read(folder/"bank.json")
    verify_bank(bank, shared["bank"], root, train_code)
    return dict(**bank, initial=shared["initial"], bank_sha=shared["bank_sha"])


def cohort(cases, expected):
    path = cases / "fresh.json"
    meta = read(path)
    split = meta["split"]
    require(split in pool.FIXED and digest(path) == expected == digest(EVIDENCE/f"c6_{split}.json"),
            "unregistered fresh cohort")
    seed, count = pool.FIXED[split]
    excludes = pool.PREVIOUS + pool.SHARDS*pool.ROWS + (pool.FIXED["dev"][1] if split == "confirm" else 0)
    require(meta["test"]["rows"] == count and meta["test"]["seed"] == seed
            and meta["test"]["excludes"] == excludes
            and meta["d4_disjoint"] is True and meta["tie_order"] == "DLRU"
            and meta["draws"] == fresh.draw_manifest(split)
            and meta["training_sha"] == digest(EVIDENCE/"c6_training.json")
            and meta["code"]["c6_fresh.py"] == digest(Path(fresh.__file__)), "unexpected cohort or draws")
    raw = (cases / "questions.bin").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == meta["questions_sha256"]
            and len(raw) == count*L and not raw.strip(b"# SG"), "question digest or encoding")
    return meta, np.frombuffer(raw.translate(TOKENS), np.uint8).reshape(count, L)


def labels(cases, meta, x):
    """Open the withheld table only after all seals and identities are verified."""
    path = cases / "test.csv"
    require(digest(path) == meta["test"]["sha256"], "withheld table digest")
    count = len(x)
    y = np.empty_like(x)
    seen = set()
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        require(rows.fieldnames == ["source", "question", "answer", "rating"], "test header")
        for i, row in zip(range(count), rows, strict=True):
            q, answer = row["question"], row["answer"]
            audit.check_route(q, answer, row["rating"])
            key = maze.key(q)
            require(key not in seen and q.encode().translate(TOKENS) == x[i].tobytes(),
                    "repeated layout or mismatched question order")
            seen.add(key)
            y[i] = np.frombuffer(answer.encode().translate(TOKENS), np.uint8)
    require(digest(path) == meta["test"]["sha256"], "withheld table changed")
    return y


def timing(path, batches):
    data = read(path)
    require(set(data) == set(METHODS), "missing timing arm")
    blocks = []
    for arm in METHODS:
        record = data[arm]
        t, peak, extra = (np.asarray(record[k]) for k in ("seconds", "peak_bytes", "extra_bytes"))
        require(t.shape == peak.shape == extra.shape == (batches,) and t.dtype.kind == "f"
                and np.isfinite(t).all() and (t > 0).all() and peak.dtype.kind in "iu"
                and extra.dtype.kind in "iu" and (peak > 0).all() and (extra >= 0).all()
                and (peak >= extra).all()
                and math.isclose(1000*t.mean()/BATCH, record["ms"], rel_tol=1e-10),
                "inconsistent timing blocks or ms per layout")
        blocks.append(np.stack((t, peak, extra), axis=-1))
    return np.stack(blocks, axis=1)


def verify_runs(requests, meta, fresh_sha, root):
    """Validate identities and the entire global partition before opening labels."""
    jobs = {}
    shards = models = common = bank = None
    for folder, expected in requests:
        folder = Path(folder)
        require(folder.name.isdecimal() and digest(folder/"sealed.json") == expected, "changed seal")
        seal = read(folder/"sealed.json")
        hashes = {k: digest(folder/f) for k, f in (
            ("frozen", "frozen.json"), ("timing", "timing.json"), ("predictions", "predictions.npz"))}
        require(seal == dict(**hashes, inference_only=True, protected_parity=True, replay_parity=True, closed_parity=True)
                and all(seal[k] is True for k in ("inference_only", "protected_parity", "replay_parity", "closed_parity")),
                "sealed artifact hash or parity mismatch")
        spec = read(folder/"frozen.json")
        i, count = spec["shard"], spec["shards"]
        split = meta["split"]
        batches = pool.FIXED[split][1] // BATCH
        require(type(count) is int and type(i) is int and 0 <= i < count <= batches
                and i not in jobs and shards in (None, count), "repeated or inconsistent shard")
        first, stop = batches*i//count, batches*(i+1)//count
        live = min(TIMED, stop-first)
        match = dict(job=folder.name, seed=SEED, batch=BATCH, split=split, gate_arms=list(TRAINED),
                     start=first*BATCH, stop=stop*BATCH,
                     n=(stop-first)*BATCH, methods=list(METHODS), diagnostic=list(SENSITIVITY),
                     steps=336, depth=84, shared_steps=966, cohort=fresh_sha,
                     questions=meta["questions_sha256"], test=meta["test"]["sha256"], schedule=meta["draws"],
                     timed_batches=live, timing=TIMING)
        require("GH200" in spec["gpu"] and spec["torch"] and all(spec[k] == v for k, v in match.items()),
                "unregistered evaluation protocol")
        uniform = {k: spec[k] for k in ("models", "code", "gpu", "torch")}
        if not jobs:
            shards, common, models = count, uniform, spec["models"]
            bank = verify_models(models, spec["code"], root)
        require(common == uniform, "models or environment changed across shards")
        info = dict(job=folder.name, shard=i, start=first*BATCH, stop=stop*BATCH,
                    sealed_sha=expected, timed_batches=live, **hashes)
        jobs[i] = (folder, info, timing(folder/"timing.json", live))
    require(jobs and len(jobs) == shards and len({p.name for p, _, _ in jobs.values()}) == shards,
            "incomplete shard coverage or repeated job")
    ordered = [jobs[i] for i in range(shards)]
    # Check the stored indices and draws as well as the claimed partition.
    # Keep only small decision arrays in memory until the route audit.
    headers = []
    for folder, info, _ in ordered:
        with np.load(folder/"predictions.npz", allow_pickle=False) as archive:
            headers.append(arrays(archive, split, info["start"], info["stop"]))
        closed_parity(folder/"predictions.npz", headers[-1])
    return ordered, headers, common, bank


def arrays(archive, split, start, stop):
    n, m = stop-start, len(METHODS)
    shape = dict(gate=(np.float32, (n, len(TRAINED))), indices=(np.int64, (n,)), draws=(np.int64, (n//BATCH, 4)),
                 score=(np.float32, (n, m, 8)), keep=(np.bool_, (n, m, 8)), choice=(np.uint8, (n, m)))
    p = {k: archive[k] for k in shape}
    require(archive["methods"].dtype.kind == "U" and archive["methods"].tolist() == list(METHODS)
            and all(p[k].dtype == dtype and p[k].shape == dims for k, (dtype, dims) in shape.items()),
            "unexpected prediction schema")
    expected = [fresh.draws(split, SEED, i) for i in range(start//BATCH, stop//BATCH)]
    require(np.array_equal(p["draws"], expected) and np.array_equal(p["indices"], np.arange(start, stop)),
            "wrong layout order or random draws")
    score, keep = p["score"], p["keep"]
    require(np.isfinite(score).all() and (score[:, :-1, :7] == score[:, :1, :7]).all()
            and np.array_equal(np.where(keep, score, -np.inf).argmax(-1), p["choice"]),
            "inconsistent protected scores or reader choices")
    gates = p["gate"]
    require(((0 <= gates) & (gates <= 1)).all() and (gates[:, 2] == 1).all(),
            "invalid intervention gate")
    return p


def closed_parity(path, p):
    """Check all closed eighth slots bitwise against the original before opening labels."""
    n = len(p["gate"])
    width = len(METHODS)-1
    with zipfile.ZipFile(path) as archive, archive.open("slot.npy") as stream:
        fmt = np.lib.format
        require(fmt.read_magic(stream) == (1, 0), "slot encoding")
        shape, fortran, dtype = fmt.read_array_header_1_0(stream)
        require(not fortran and dtype == np.uint8 and shape == (n, width, L), "slot schema")
        for lo in range(0, n, 128):
            high = min(lo+128, n)
            slots = np.frombuffer(stream.read((high-lo)*width*L), np.uint8).reshape(high-lo, width, L)
            closed = p["gate"][lo:high] == 0
            same = (slots[:, :len(TRAINED)] == slots[:, METHODS.index("release"), None]).all(-1)
            require((~closed | same).all(), "closed gate changed the released grid")
        require(not stream.read(1), "trailing slot bytes")


def gate_summary(shared, outcomes, gate):
    """Partition by release validity, then describe outcomes at each opening strength."""
    covered = shared.any(1)
    release = outcomes[:, METHODS.index("release")]
    success = release[:, 2]
    arms = {}
    for i, arm in enumerate(TRAINED):
        strength, hit, picked = gate[:, i], outcomes[:, i, 2], outcomes[:, i, 0]

        def describe(mask):
            v = strength[mask]
            closed = int((v == 0).sum())
            return dict(n=len(v), closed=closed, closed_pct=100*closed/len(v) if len(v) else None,
                        partial=int(((0 < v) & (v < 1)).sum()), fully_open=int((v == 1).sum()),
                        mean=float(v.mean(dtype=np.float64)) if len(v) else None,
                        release_correct=int(success[mask].sum()), both_correct=int((mask & success & hit).sum()),
                        worker_correct=int(hit[mask].sum()), returned_correct=int(picked[mask].sum()),
                        gains=int((mask & hit & ~success).sum()), losses=int((mask & ~hit & success).sum()),
                        returned_gains=int((mask & picked & ~release[:, 0]).sum()),
                        returned_losses=int((mask & ~picked & release[:, 0]).sum()))

        arms[arm] = {name: describe(mask) for name, mask in (
            ("all", np.ones_like(covered)), ("covered", covered), ("opportunity", ~covered),
            ("release_success", ~covered & success), ("release_failure", ~covered & ~success))}
        arms[arm]["opportunity"]["by_opening"] = {
            name: describe(~covered & mask) for name, mask in (
                ("closed", strength == 0), ("partial", (strength > 0) & (strength < 1)),
                ("fully_open", strength == 1))}
    return arms


def summarize(shared, outcomes, selected_seven, gate, split):
    """Apply the registered comparisons in order, never treating development as confirmatory."""
    require(split in pool.FIXED and gate.shape == (len(shared), len(TRAINED)), "wrong split or gates")
    # C5's analysis validates a fixed schema. Its third policy is named
    # standard, but the paired arithmetic is independent of that name.
    require(tuple("ungated" if k == "standard" else k for k in c5.METHODS) == METHODS,
            "incompatible paired analysis")
    data = {arm: outcomes[:, i, None, :] for i, arm in enumerate(c5.METHODS)}
    report = c5_analysis.summarize(shared.any(1, keepdims=True), data)
    for k in ("methods", "contrasts"):
        report[k]["ungated"] = report[k].pop("standard")
    report["seven"] = dict(original_four_empty=int((~shared[:, :4].any(1)).sum()),
                           available=int(shared.any(1).sum()), returned=int(selected_seven.sum()))
    for i, arm in enumerate(METHODS[:-1]):
        correct = outcomes[:, i, 0]
        report["methods"][arm]["vs_seven"] = dict(
            gains=int((~selected_seven & correct).sum()), harms=int((selected_seven & ~correct).sum()))
    report["gates"] = gate_summary(shared, outcomes, gate)
    report["interpretation"]["gates"] = (
        "Gate strength ranges from zero (closed) to one (fully open). Ungated is always one. "
        "Release success and failure partition the layouts where the seven protected attempts failed. "
        "Gains and losses compare the eighth worker against the same-noise release. Returned gains "
        "and losses compare the actual reader choices. Within an opening group, both_correct out of "
        "release_correct measures preservation, and gains out of n minus release_correct measures "
        "new rescue. Opening groups reflect model choices and all gate breakdowns are descriptive.")
    tests, active = {}, split == "confirm"
    for arm in SEQUENCE:
        contrast = report["contrasts"][arm]
        primary = contrast["conditional_worker"]
        ci = primary["ci95_pp"]
        meets = ci is not None and ci[0] > 0 and primary["layouts_any_difference"] >= 20
        tests[arm] = dict(tested_in_sequence=active, meets_threshold=meets, passed=active and meets,
                          positive_return=contrast["returned"]["net"] > 0)
        active = active and meets
    pattern = all(tests[a]["meets_threshold"] and tests[a]["positive_return"] for a in SEQUENCE[:2])
    report["decision"] = dict(
        order=list(SEQUENCE), split=split, exploratory=split == "dev", tests=tests, sequence_passed=active,
        primary_passed=tests["release"]["passed"], rescue_and_return_criteria_met=pattern,
        development_screen_passed=split == "dev" and pattern,
        confirmation_criteria_passed=split == "confirm" and pattern, second_seed_required=True,
        gate_value_passed=tests["ungated"]["passed"],
        scope="One fit on generated Maze. Development is exploratory. Confirmation requires rescue over "
              "release and private with improved strict returns. Later tests are descriptive after any "
              "rescue test fails. Scaling also requires independent replication on a second training seed.")
    return report


def score(cases, fresh_sha, requests, training_root):
    meta, x = cohort(cases, fresh_sha)
    jobs, headers, common, bank = verify_runs(requests, meta, fresh_sha, training_root)
    y = labels(cases, meta, x)
    # C5 and C6 have identical grid slots and duplicate rules. C5's streaming
    # replay only uses order and width, all C6-specific headers were checked above.
    rows = [c5.replay(folder, info, p, x, y) for (folder, info, _), p in zip(jobs, headers, strict=True)]
    report = summarize(*(np.concatenate(parts) for parts in zip(*rows, strict=True)),
                       gate=np.concatenate([p["gate"] for p in headers]), split=meta["split"])
    costs = c5.timing_summary(np.concatenate([t for _, _, t in jobs]))
    costs["ungated"] = costs.pop("standard")
    report.update(seed=SEED, split=meta["split"], cohort=fresh_sha, questions=meta["questions_sha256"],
                  test=meta["test"]["sha256"], schedule=meta["draws"]["schedule_sha256"],
                  verified=True, bank=bank, **common, jobs=[info for _, info, _ in jobs],
                  adjudication={f.name: digest(f) for f in (
                      Path(__file__), Path(c5.__file__), Path(c5_analysis.__file__), Path(fresh.__file__),
                      Path(pool.__file__), Path(audit.__file__), HERE.parent/"robustness"/"maze_verify.py",
                      HERE/"C6_LOCK.md", HERE/"C6_MINE.md")},
                  timing=costs, batch=BATCH, timing_protocol=TIMING, shared_solver_steps_per_layout=966)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--fresh-sha", required=True)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--run", nargs=2, action="append", required=True, metavar=("JOBDIR", "SEAL_SHA"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = score(args.cases, args.fresh_sha, args.run, args.training_root)
    with args.out.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["decision"], allow_nan=False))
