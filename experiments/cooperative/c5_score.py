"""Verify all C5 prediction shards, then score strict routes offline on CPU.

python3 -B -m experiments.cooperative.c5_score CASES --fresh-sha HASH \
    --training-root ROOT --run JOBDIR SEAL_SHA [--run JOBDIR SEAL_SHA ...] \
    --out REPORT.json

CASES contains fresh.json, questions.bin and the withheld test.csv. Supply
every shard exactly once with its independently recorded sealed.json hash.
ROOT/jobs/JOB needs done.json and code.txt for the bank and three fits,
plus config.json for each fit. Only aggregate statistics and receipts leave
this module. Candidate grids, labels, layout indices and paths stay private.
"""
import argparse
from contextlib import ExitStack
import csv
import hashlib
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from . import c5_analysis, c5_fresh as fresh
from ..robustness.maze_verify import independent_score


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
REGISTERED = EVIDENCE / "c5_fresh.json"
SEED, COUNT, BATCH, L, TIMED = 17, fresh.COUNT, fresh.BATCH, 900, 16
TRAINED = ("full", "private", "standard")
SENSITIVITY = ("single", "endpoint", "first4", "hide")
METHODS = (*TRAINED, "release", "retry", *SENSITIVITY, "all_adapted")
SEQUENCE = ("private", "standard", "release", "retry")
TOKENS = bytes.maketrans(b"# SGo", bytes([1, 2, 3, 4, 5]))
SOURCE = ["9643692", "d9ed5b1bd6d9008b6b66fff7660fd11a3716da3739f0b92f071d0b68de16ff09"]
RETRY = ["9781438", "111b6821937fffa22cb1c74cf0b09f27636bc7f7c74cedf779494751bdffb822"]
RELEASE = "812d1092870f30a7becc169a3526ec43b0c48a532107f69cd3cca2c8feb87cde"
READER = "6d50cd2bb9d838ed5db44090833cd6a0ca373a6d14cca9f71bc64b3e3701fc38"
TIMING = ("One complete warmup per policy. Then synchronized device questions to selected device "
          "grid on the first timed_batches global batches of this shard, rotating method order. "
          "All readouts, including unused source energies, charged. Peak includes all resident "
          "weights. all_adapted uses one wave of eight, depth 42. The other methods run two logical waves in three serial batches, depth 126.")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def sha(s):
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def manifest(path):
    entries = [line.split() for line in path.read_text().splitlines()]
    code = {name: h for h, name in entries}
    require(len(entries) == len(code) and all(sha(s) for s in code.values())
            and code["LOCK.md"] == digest(HERE / "C5_LOCK.md"), "unexpected C5 stage")
    return code


def stage(prefix, checksum=None, code=None):
    """Use the archived release matching the submitted code, including retries."""
    for path in sorted(EVIDENCE.glob(prefix+"[0-9]*.sha256")):
        if checksum is not None and digest(path) != checksum:
            continue
        files = manifest(path)
        python = {k: v for k, v in files.items() if k.endswith(".py")}
        if code is None or python == code:
            return python
    raise ValueError(f"unregistered {prefix} stage")


def verify_models(models, code, root):
    fits = models["fits"]
    require(models == dict(fits=fits, source_solver=SOURCE, retry_solver=RETRY,
                           release=RELEASE, reader=READER) and set(fits) == set(TRAINED)
            and len({f["job"] for f in fits.values()}) == len(TRAINED)
            and len({f["checkpoint"] for f in fits.values()}) == len(TRAINED),
            "unexpected solver, reader or specialist fits")
    stage("j", code=code)
    train_code = dict(code)
    del train_code["c5_evaluate.py"]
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
                and cfg["release"] == RELEASE and cfg["ema"] == .995 and cfg["batch"] == 8
                and cfg["peak_rate"] == .00035 and sha(cfg["initial"]), "fit receipt mismatch")
        stage("f", checksum=fit["code"], code=train_code)
        common = {k: v for k, v in cfg.items() if k != "arm"}
        require(shared is None or shared == common, "unmatched training conditions")
        shared = common
    require(shared["bank"].isdecimal() and sha(shared["bank_sha"]), "invalid bank identity")
    folder = root / "jobs" / shared["bank"]
    bank = read(folder/"done.json")
    require(bank["job"] == folder.name and bank["sha256"] == shared["bank_sha"]
            and bank["code"] == digest(folder/"code.txt") and bank["seed"] == SEED
            and bank["private_job"] == RETRY[0] and bank["training_origin"]["solver"] == SOURCE
            and bank["groups"] == [1519, 1536, 1536] and bank["draws"] == 2, "wrong training bank")
    stage("h", checksum=bank["code"])
    return dict(job=folder.name, sha256=bank["sha256"], done=digest(folder/"done.json"),
                code=bank["code"], initial=shared["initial"])


def cohort(cases, expected):
    path = cases / "fresh.json"
    require(digest(path) == expected == digest(REGISTERED), "unregistered fresh cohort")
    meta = read(path)
    require(meta["test"]["rows"] == COUNT and meta["test"]["seed"] == fresh.SEED
            and meta["d4_disjoint"] is True and meta["tie_order"] == "DLRU"
            and meta["draws"] == fresh.draw_manifest()
            and meta["previous"][fresh.C3] == [fresh.c3.COUNT, fresh.C3_SHA]
            and meta["code"]["c5_fresh.py"] == digest(Path(fresh.__file__)), "unexpected cohort or draws")
    raw = (cases / "questions.bin").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == meta["questions_sha256"]
            and len(raw) == COUNT*L and not raw.strip(b"# SG"), "question digest or encoding")
    return meta, np.frombuffer(raw.translate(TOKENS), np.uint8).reshape(COUNT, L)


def labels(cases, meta, x):
    """Open the withheld table only after all seals and identities are verified."""
    path = cases / "test.csv"
    require(digest(path) == meta["test"]["sha256"], "withheld table digest")
    y = np.empty_like(x)
    seen = set()
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        require(rows.fieldnames == ["source", "question", "answer", "rating"], "test header")
        for i, row in zip(range(COUNT), rows, strict=True):
            q, answer = row["question"], row["answer"]
            fresh.audit.check_route(q, answer, row["rating"])
            key = fresh.maze.key(q)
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


def timing_summary(blocks):
    result = {}
    for i, arm in enumerate(METHODS):
        t, peak, extra = blocks[:, i].T
        independent = arm in ("all_adapted", "private", "release", "retry", "hide")
        result[arm] = dict(timed_batches=len(t), timed_layouts=len(t)*BATCH,
                           seconds=float(t.sum()), ms_per_layout=float(1000*t.mean()/BATCH),
                           median_batch_ms=float(1000*np.median(t)), p95_batch_ms=float(1000*np.quantile(t, .95)),
                           peak_bytes=int(peak.max()), peak_extra_bytes=int(extra.max()),
                           total_solver_steps=336, measured_depth=42 if arm == "all_adapted" else 126,
                           logical_depth=42 if arm == "all_adapted" else 84,
                           dependency_depth=42 if independent else 84)
    return result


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
        require(seal == dict(**hashes, inference_only=True, protected_parity=True, replay_parity=True)
                and all(seal[k] is True for k in ("inference_only", "protected_parity", "replay_parity")),
                "sealed artifact hash or parity mismatch")
        spec = read(folder/"frozen.json")
        i, count = spec["shard"], spec["shards"]
        batches = COUNT // BATCH
        require(type(count) is int and type(i) is int and 0 <= i < count <= batches
                and i not in jobs and shards in (None, count), "repeated or inconsistent shard")
        first, stop = batches*i//count, batches*(i+1)//count
        live = min(TIMED, stop-first)
        match = dict(job=folder.name, seed=SEED, batch=BATCH, start=first*BATCH, stop=stop*BATCH,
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
            headers.append(arrays(archive, info["start"], info["stop"]))
    return ordered, headers, common, bank


def arrays(archive, start, stop):
    n, m = stop-start, len(METHODS)
    shape = dict(indices=(np.int64, (n,)), draws=(np.int64, (n//BATCH, 4)),
                 score=(np.float32, (n, m, 8)), keep=(np.bool_, (n, m, 8)), choice=(np.uint8, (n, m)))
    p = {k: archive[k] for k in shape}
    require(archive["methods"].dtype.kind == "U" and archive["methods"].tolist() == list(METHODS)
            and all(p[k].dtype == dtype and p[k].shape == dims for k, (dtype, dims) in shape.items()),
            "unexpected prediction schema")
    expected = [fresh.draws(SEED, i) for i in range(start//BATCH, stop//BATCH)]
    require(np.array_equal(p["draws"], expected) and np.array_equal(p["indices"], np.arange(start, stop)),
            "wrong layout order or random draws")
    score, keep = p["score"], p["keep"]
    require(np.isfinite(score).all() and (score[:, :-1, :7] == score[:, :1, :7]).all()
            and np.array_equal(np.where(keep, score, -np.inf).argmax(-1), p["choice"]),
            "inconsistent protected scores or reader choices")
    return p


def first_occurrences(grids):
    """Single-bank reader keeps the earliest of all equal answers."""
    keep = np.ones(grids.shape[:2], bool)
    for i in range(1, grids.shape[1]):
        keep[:, i] = ~(grids[:, :i] == grids[:, i:i+1]).all(-1).any(-1)
    return keep


def grade(x, y, original, slot, adapted, keep, choice):
    """Grade each of 24 distinct computation slots only once per layout."""
    require(max(original.max(), slot.max(), adapted.max()) <= 5, "invalid answer token")
    new = ~(slot[:, :, None] == original[:, None]).all(-1).any(-1)
    require((keep[:, :-1, :7] == first_occurrences(original)[:, None]).all()
            and np.array_equal(keep[:, :-1, 7], new)
            and np.array_equal(keep[:, -1], first_occurrences(adapted)), "duplicate retention")
    hit = independent_score(x[:, None], y[:, None], np.concatenate((original, slot, adapted), axis=1))
    require(not (hit["exact"] & ~hit["strict"]).any()
            and not (hit["strict"] & ~hit["shortest"]).any(), "inconsistent route metrics")

    def panels(flags):
        result = np.empty_like(keep)
        result[:, :-1, :7] = flags[:, None, :7]
        result[:, :-1, 7] = flags[:, 7:-8]
        result[:, -1] = flags[:, -8:]
        return result

    def selected(flags):
        return np.take_along_axis(flags, choice[..., None], axis=-1)[..., 0]

    strict = panels(hit["strict"])
    outputs = np.stack((selected(strict), strict.any(-1), strict[:, :, 7],
                        selected(panels(hit["exact"]))), axis=-1)
    return hit["strict"][:, :7], outputs


def replay(folder, info, p, x, y):
    """Stream three grid arrays in lockstep. An unsharded file exceeds 1 GB inflated."""
    path = folder / "predictions.npz"
    start, stop = info["start"], info["stop"]
    widths = dict(protected=7, slot=len(METHODS)-1, adapted=8)
    names = {k+".npy" for k in (*widths, *p, "methods")}
    with zipfile.ZipFile(path) as archive, ExitStack() as stack:
        require(len(archive.namelist()) == len(names) and set(archive.namelist()) == names,
                "duplicate or unexpected prediction keys")
        streams = []
        for name, width in widths.items():
            stream = stack.enter_context(archive.open(name+".npy"))
            fmt = np.lib.format
            require(fmt.read_magic(stream) == (1, 0), "grid encoding")
            shape, fortran, dtype = fmt.read_array_header_1_0(stream)
            require(not fortran and dtype == np.uint8 and shape == (stop-start, width, L), "grid schema")
            streams.append(stream)
        shared = np.empty((stop-start, 7), bool)
        outcomes = np.empty((stop-start, len(METHODS), 4), bool)
        for lo in range(0, stop-start, 64):
            hi = min(lo+64, stop-start)
            grids = [np.frombuffer(f.read((hi-lo)*w*L), np.uint8).reshape(hi-lo, w, L)
                     for f, w in zip(streams, widths.values(), strict=True)]
            local, world = slice(lo, hi), slice(start+lo, start+hi)
            shared[local], outcomes[local] = grade(x[world], y[world], *grids, p["keep"][local], p["choice"][local])
        require(not any(f.read(1) for f in streams), "trailing grid bytes")
    require(digest(path) == info["predictions"], "predictions changed during replay")
    seven = np.where(p["keep"][:, 0, :7], p["score"][:, 0, :7], -np.inf).argmax(-1)
    return shared, outcomes, shared[np.arange(stop-start), seven]


def summarize(shared, outcomes, selected_seven):
    """Run the registered sequence, retaining all descriptive comparisons."""
    data = {arm: outcomes[:, i, None, :] for i, arm in enumerate(METHODS)}
    report = c5_analysis.summarize(shared.any(1, keepdims=True), data)
    report["seven"] = dict(original_four_empty=int((~shared[:, :4].any(1)).sum()),
                           available=int(shared.any(1).sum()), returned=int(selected_seven.sum()))
    for arm in METHODS[:-1]:
        correct = data[arm][:, 0, 0]
        report["methods"][arm]["vs_seven"] = dict(
            gains=int((~selected_seven & correct).sum()), harms=int((selected_seven & ~correct).sum()))
    tests, active = {}, True
    for arm in SEQUENCE:
        primary = report["contrasts"][arm]["conditional_worker"]
        ci = primary["ci95_pp"]
        passes = ci is not None and ci[0] > 0 and primary["layouts_any_difference"] >= 20
        tests[arm] = dict(tested_in_sequence=active, meets_threshold=passes, passed=active and passes)
        active = active and passes
    harms = [arm for arm in (*SEQUENCE, "all_adapted")
             if report["contrasts"][arm]["returned"]["net"] < 0]
    report["decision"] = dict(order=list(SEQUENCE), tests=tests, sequence_passed=active,
                              primary_passed=tests[SEQUENCE[0]]["passed"],
                              lower_overall_strict_than=harms, scaling_veto=bool(harms),
                              scope="One fit on generated Maze. Later comparisons are descriptive after a failure.")
    return report


def score(cases, fresh_sha, requests, training_root):
    meta, x = cohort(cases, fresh_sha)
    jobs, headers, common, bank = verify_runs(requests, meta, fresh_sha, training_root)
    y = labels(cases, meta, x)
    rows = [replay(folder, info, p, x, y) for (folder, info, _), p in zip(jobs, headers, strict=True)]
    report = summarize(*(np.concatenate(parts) for parts in zip(*rows, strict=True)))
    report.update(seed=SEED, cohort=fresh_sha, questions=meta["questions_sha256"],
                  test=meta["test"]["sha256"], schedule=meta["draws"]["schedule_sha256"],
                  verified=True, bank=bank, **common, jobs=[info for _, info, _ in jobs],
                  adjudication={f.name: digest(f) for f in (
                      Path(__file__), Path(c5_analysis.__file__), Path(fresh.audit.__file__),
                      HERE.parent/"robustness"/"maze_verify.py", HERE/"C5_LOCK.md")},
                  timing=timing_summary(np.concatenate([t for _, _, t in jobs])),
                  batch=BATCH, timing_protocol=TIMING, shared_solver_steps_per_layout=966)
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
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["decision"], allow_nan=False))
