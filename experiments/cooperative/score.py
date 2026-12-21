"""Offline CPU replay of the two sealed C3 fit families, with no model calls.

python3 -B -m experiments.cooperative.score CASES --fresh-sha HASH \
    --run JOB_DIR SEALED_SHA --run JOB_DIR SEALED_SHA [--run ...] \
    [--training-root ROOT] [--stage TRAINING_SHA_FILE] --out REPORT.json

CASES contains fresh.json, questions.bin and the withheld test.csv. Supply
every inference shard exactly once with the hash printed by evaluate.py.
ROOT, if supplied, contains jobs/SEED/JOB/{config,done}.json. No per-layout
observations, candidate grids, labels or local filesystem paths are exported.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from . import evaluate as ev, fresh
from .evaluate import BATCH, COUNT, METHODS, SEEDS, STEPS, TRAINED, digest, require
from ..robustness.maze_verify import independent_score


HERE = Path(__file__).resolve().parent
REGISTERED = HERE / "evidence/fresh.json"
STAGE = HERE / "evidence/c1.sha256"
METRICS = ("strict", "exact", "shortest")
RIVALS = ("single", "private", "native", *ev.SENSITIVITY)
PAIRS = tuple(("linked", m) for m in RIVALS) + (
    ("single", "private"), ("single", "native"), ("private", "native"))
WIDTH, K, L = 8, 4, 900
REPS, BOOT_SEED = 50000, 27611
CACHES = {17: "9702898", 53: "9702899"}
READERS = {17: "6d50cd2bb9d838ed5db44090833cd6a0ca373a6d14cca9f71bc64b3e3701fc38",
           53: "2d580d3e946c0bed65dd1620a2168204468a3df4082b6b8ad9d72a15c38eadcc"}


def read(path):
    return json.loads(path.read_text())


def sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def training_code(path):
    rows = [s.split() for s in path.read_text().splitlines()]
    code = {name: h for h, name in rows if name.endswith(".py") or name in
            ("validation.json", "LOCK.md", "run.slurm")}
    require(len({name for _, name in rows}) == len(rows) and all(sha(h) for h, _ in rows)
            and code["LOCK.md"] == digest(HERE/"LOCK.md")
            and all(name in code for name in ("controller.py", "c3train.py", "credit.py",
                                              "rollout.py", "branches.py", "challengers.py")),
            "unexpected training stage")
    return code


def cache(seed):
    job = CACHES[seed]
    path = HERE.parent/"paired_generation/evidence/jobs"/job/"done.json"
    return [job, digest(path)], read(path)["config"]


def verify_models(seed, models, code, training_root):
    bank, origin = cache(seed)
    fits = models["fits"]
    require(set(fits) == set(TRAINED) and models["reader"] == READERS[seed]
            and models["source_cache"] == bank and models["source_solver"] == origin["solver"]
            and len({p["job"] for p in fits.values()}) == len(TRAINED), "training provenance")
    common, checks = None, {}
    for arm, fit in fits.items():
        require(fit["job"].isdecimal() and fit["step"] == STEPS and sha(fit["checkpoint"]),
                "expected final EMA from numeric training job")
        if training_root is None:
            continue
        root = training_root/"jobs"/str(seed)/fit["job"]
        done, cfg = read(root/"done.json"), read(root/"config.json")
        require(set(done)=={"step","seconds","arm","seed","sha256"} and done["seconds"]>0
                and done["step"] == cfg["steps"] == STEPS
                and done["arm"] == cfg["arm"] == arm and done["seed"] == cfg["seed"] == seed
                and done["sha256"] == fit["checkpoint"] and cfg["code"] == code
                and cfg["reader"] == READERS[seed] and cfg["cache"] == bank
                and cfg["origin"] == origin and cfg["batch"] == 4 and cfg["ema"] == .995
                and cfg["warm"] == 300 and cfg["peak"] == [.00035, .000003],
                "training receipt differs from final checkpoint")
        shared = {k:v for k,v in cfg.items() if k != "arm"}
        require(common is None or shared == common, "unmatched fits")
        common = shared
        checks[arm] = digest(root/"done.json")
    return checks


def timing(path, n):
    data = read(path)
    require(set(data) == set(METHODS), "missing timing arm")
    out = []
    for method in METHODS:
        row = data[method]
        times, peaks = np.asarray(row["seconds"]), np.asarray(row["extra_bytes"])
        require(times.shape == peaks.shape == (n//BATCH,) and times.dtype.kind == "f"
                and np.isfinite(times).all() and (times > 0).all() and peaks.dtype.kind in "iu"
                and (peaks >= 0).all() and math.isclose(1000*times.sum()/n, row["ms"], rel_tol=1e-10),
                "invalid timing blocks or ms per layout")
        out.append(np.stack((times, peaks), axis=1))
    return np.stack(out)


def verify_runs(requests, meta, fresh_sha, stage, training_root):
    """Verify all seals, inputs, frozen identities and coverage before opening labels."""
    code = training_code(stage)
    inference = {name:h for name,h in code.items() if name.endswith(".py")}
    inference["evaluate.py"] = digest(HERE/"evaluate.py")
    jobs, models, receipts, totals = {}, {}, {}, {}
    for folder, expected in requests:
        folder = Path(folder)
        require(digest(folder/"sealed.json") == expected, "changed seal")
        seal = read(folder/"sealed.json")
        require(all(seal[k] is True for k in ("inference_only","protected_parity","replay_parity"))
                and all(digest(folder/f) == seal[k] for k,f in
                        (("frozen","frozen.json"), ("timing","timing.json"), ("predictions","predictions.npz"))),
                "sealed artifact hash or parity mismatch")
        spec = read(folder/"frozen.json")
        seed, shard, count = spec["seed"], spec["shard"], spec["shards"]
        require(seed in SEEDS and type(shard) is int and type(count) is int
                and totals.setdefault(seed, count) == count and (seed,shard) not in jobs,
                "unknown seed, repeated shard or inconsistent partition")
        first, stop = ev.bounds(shard, count)
        n = BATCH * (stop-first)
        match = dict(job=folder.name, batch=BATCH, start=first*BATCH, stop=stop*BATCH, n=n,
                     methods=list(METHODS), diagnostic=list(ev.SENSITIVITY), steps=336, depth=84,
                     source_steps=42, recipient_steps=42, observations=[[2,4,6],[20,22,24]],
                     release=[18,30], code=inference, cohort=fresh_sha, questions=meta["questions_sha256"],
                     test=meta["test"]["sha256"], schedule=meta["draws"])
        require(folder.name.isdecimal() and "GH200" in spec["gpu"] and spec["torch"]
                and all(spec[k] == v for k,v in match.items()), "unregistered evaluation protocol")
        if seed not in models:
            models[seed] = spec["models"]
            receipts[seed] = verify_models(seed, models[seed], code, training_root)
        require(spec["models"] == models[seed], "models changed across shards")
        info = dict(seed=seed, shard=shard, job=folder.name, start=spec["start"], stop=spec["stop"],
                    gpu=spec["gpu"], torch=spec["torch"], sealed_sha=expected, **seal)
        jobs[seed,shard] = (folder, info, timing(folder/"timing.json", n))
    require(set(totals) == set(SEEDS) and len(jobs) == sum(totals.values()), "incomplete shard coverage")
    require(len({f["checkpoint"] for m in models.values() for f in m["fits"].values()}) == 6,
            "expected six distinct EMA exports")
    return [jobs[k] for k in sorted(jobs)], models, receipts


def labels(cases, meta, x):
    path = cases / "test.csv"
    require(digest(path) == meta["test"]["sha256"], "changed withheld labels")
    encoded = bytearray()
    with path.open(newline="") as src:
        for i,row in enumerate(csv.DictReader(src)):
            q, answer = row["question"], row["answer"]
            fresh.audit.check_route(q, answer, row["rating"])
            require(np.frombuffer(q.encode().translate(TOKENS), np.uint8).tolist() == x[i].tolist(),
                    "question order differs from sealed inputs")
            encoded.extend(answer.encode().translate(TOKENS))
    return np.frombuffer(encoded, np.uint8).reshape(COUNT, L)


TOKENS = bytes.maketrans(b"# SGo", bytes([1,2,3,4,5]))


def validate_arrays(p, info):
    n, m = info["stop"]-info["start"], len(METHODS)
    expected = {"score": (np.float32,(n,m,WIDTH)), "keep": (np.bool_,(n,m,WIDTH)),
                "choice": (np.uint8,(n,m)), "support": (np.uint8,(n,m,2,K)),
                "rms": (np.float32,(n,m,2,K)), "recipient_selected": (np.bool_,(n,m)),
                "recipient_changed": (np.bool_,(n,m,K)), "indices": (np.int64,(n,)),
                "draws": (np.int64,(n//BATCH,2))}
    require(set(p) == set(expected) | {"methods"} and p["methods"].tolist() == list(METHODS)
            and all(p[k].dtype == dtype and p[k].shape == shape for k,(dtype,shape) in expected.items()),
            "invalid deployment arrays")
    seq = [fresh.draws(info["seed"], j) for j in range(info["start"]//BATCH,info["stop"]//BATCH)]
    require(np.array_equal(p["draws"], seq)
            and np.array_equal(p["indices"], np.arange(info["start"], info["stop"])), "layout or draw mismatch")
    score, keep, choice = (p[k] for k in ("score", "keep", "choice"))
    require(np.isfinite(score).all() and (score[:,:,:K] == score[:,:1,:K]).all()
            and np.array_equal(np.where(keep, score, -np.inf).argmax(-1), choice)
            and np.array_equal(choice >= K, p["recipient_selected"]), "reader decision or protected score")
    rms, support = p["rms"], p["support"]
    require(np.isfinite(rms).all() and (rms >= 0).all() and np.array_equal(rms > 0, support > 0)
            and support.max() <= 72 and not support[:,[METHODS.index("native"), METHODS.index("off")]].any(),
            "invalid intervention")


def check_grids(grid, keep, changed):
    require(grid.max() <= 5 and (grid[:,:,:K] == grid[:,:1,:K]).all(), "protected grids or token range")
    require(np.array_equal(changed, (grid[:,:,K:] != grid[:,:1,K:]).any(-1)), "recipient changes")
    # Zero energy means that an equal grid at any earlier index wins the duplicate tie.
    expected = np.ones_like(keep)
    for i in range(1, WIDTH):
        expected[:,:,i] = ~(grid[:,:,:i] == grid[:,:,i:i+1]).all(-1).any(-1)
    require(np.array_equal(keep, expected), "invalid first-duplicate rule")


def replay(folder, info, x, y):
    """Stream grid.npy in small blocks. An unsharded file exceeds 1.6 GB inflated."""
    path = folder / "predictions.npz"
    n, m = info["stop"]-info["start"], len(METHODS)
    with np.load(path,allow_pickle=False) as archive:
        require(len(set(archive.files)) == len(archive.files) and "grid" in archive, "prediction keys")
        p = {k:archive[k] for k in archive.files if k != "grid"}
    validate_arrays(p,info)
    flags = {k:np.empty((n,m,WIDTH),bool) for k in METRICS}
    with zipfile.ZipFile(path) as archive, archive.open("grid.npy") as stream:
        fmt = np.lib.format
        require(fmt.read_magic(stream) == (1,0), "unexpected grid encoding")
        shape, fortran, dtype = fmt.read_array_header_1_0(stream)
        require(shape == (n,m,WIDTH,L) and not fortran and dtype == np.uint8, "grid dimensions")
        for lo in range(0,n,64):
            hi = min(n,lo+64)
            chunk = slice(lo,hi)
            world = slice(info["start"]+lo, info["start"]+hi)
            grid = np.frombuffer(stream.read((hi-lo)*m*WIDTH*L), np.uint8).reshape(hi-lo,m,WIDTH,L)
            check_grids(grid,p["keep"][chunk],p["recipient_changed"][chunk])
            result = independent_score(x[world,None,None,:], y[world,None,None,:], grid)
            for name in METRICS:
                flags[name][chunk] = result[name]
        require(not stream.read(1), "trailing grid bytes")
    require(digest(path) == info["predictions"], "predictions changed during replay")
    require(not (flags["exact"] & ~flags["strict"]).any()
            and not (flags["strict"] & ~flags["shortest"]).any(), "inconsistent scoring")
    return flags, p["choice"], np.where(p["keep"][:,0,:K],p["score"][:,0,:K],-np.inf).argmax(-1)


def paired(left, right):
    """Multinomial resampling of the empirical whole-layout paired differences.

    Both fit outcomes always travel together. After summing within layout there
    are only five possible values. Drawing their multiplicities is exactly the
    marginal bootstrap distribution for this statistic without a 50k x N array.
    """
    require(left.dtype == right.dtype == bool and left.shape == right.shape and
            left.ndim == 2 and left.shape[0] == 2 and left.shape[1], "unaligned paired observations")
    d = left.astype(np.int8) - right
    n = d.shape[1]
    totals = d.sum(0)
    values, counts = np.unique(totals, return_counts=True)
    ci = None
    if len(values) > 1:
        samples = np.random.default_rng(BOOT_SEED).multinomial(n, counts/n, size=REPS)
        pct = (samples @ values) * (100 / (2*n))
        ci = np.quantile(pct, [.025,.975]).tolist()
    def summary(v):
        return dict(n=v.size, gains=int((v>0).sum()), losses=int((v<0).sum()),
                    change_pp=100*float(v.mean()))
    return dict(**summary(d), by_fit={str(s):summary(row) for s,row in zip(SEEDS,d,strict=True)},
                ci95_pp=ci, degenerate=ci is None,
                positive=bool(ci is not None and ci[0]>0 and (d.sum(1)>0).all()))


def rates(hit, chosen, donor):
    """All arrays here retain the same fit and layout axes, optionally flattened."""
    available = hit.any(-1)
    empty = ~hit[...,:K].any(-1)
    restored = empty & chosen
    return dict(n=chosen.size, selected=int(chosen.sum()), available=int(available.sum()),
                selected_pct=100*float(chosen.mean()), available_pct=100*float(available.mean()),
                missed_available=int((available & ~chosen).sum()),
                original_four_selected=int(donor.sum()), original_four_empty=int(empty.sum()),
                new_coverage=int((empty & available).sum()), rescues=int(restored.sum()),
                rescue_pct=100*int(restored.sum())/int(empty.sum()) if empty.any() else None,
                gains_vs_four=int((chosen & ~donor).sum()), harms_vs_four=int((~chosen & donor).sum()))


def timing_summary(t):
    times = t[...,0]
    return dict(batches=times.size, batch_size=BATCH, total_seconds=float(times.sum()),
                ms_per_layout=float(times.mean())*1000/BATCH,
                median_batch_ms=1000*float(np.median(times)),
                p95_batch_ms=1000*float(np.quantile(times, .95)),
                peak_extra_bytes=int(t[...,1].max()))


def by_fit_and_all(fn, *args):
    return dict(overall=fn(*args), by_fit={str(s):fn(*(a[i] for a in args)) for i,s in enumerate(SEEDS)})


def summarize(flags, choices, original, times):
    methods = {}
    for i, method in enumerate(METHODS):
        independent = method in ("native", "private", "off")
        methods[method] = dict(timing=by_fit_and_all(timing_summary,times[:,:,i]),
                               solver_steps=336, measured_depth=84,
                               potential_depth=42 if independent else 84,
                               guidance_calls_per_recipient=0 if method in ("native","off") else 2)
    contrasts = {f"{a}-{b}":{} for a,b in PAIRS}
    for metric, hit in flags.items():
        selected = np.take_along_axis(hit, choices[...,None], -1)[...,0]
        available = hit.any(-1)
        donor = np.take_along_axis(hit[:,:,0,:K],original[...,None], -1)[...,0]
        for i, method in enumerate(METHODS):
            methods[method][metric] = by_fit_and_all(rates,hit[:,:,i],selected[:,:,i],donor)
        for a,b in PAIRS:
            i,j = METHODS.index(a), METHODS.index(b)
            contrasts[f"{a}-{b}"][metric] = dict(
                selected=paired(selected[:,:,i],selected[:,:,j]),
                available=paired(available[:,:,i],available[:,:,j]))
    gates, proceed = [], True
    for rival in ("single","private"):
        name = "linked-"+rival
        strict = contrasts[name]["strict"]
        success = proceed and strict["selected"]["positive"]
        gates.append(dict(contrast=name, confirmatory=proceed, passed=success,
                          availability_improved=strict["available"]["change_pp"]>0,
                          availability_positive_interval_and_both_fits=strict["available"]["positive"]))
        proceed = success
    return dict(layouts=choices.shape[1], fit_seeds=list(SEEDS), decisions_per_method=original.size,
                primary="selected strict success", fixed_sequence=gates, primary_pass=proceed,
                improved_availability_vs_both=all(t["availability_improved"] for t in gates),
                bootstrap=dict(unit="whole layout, two fits retained together", draws=REPS,
                               seed=BOOT_SEED, interval="two-sided percentile 95%, null if degenerate"),
                methods=methods, contrasts=contrasts, notes=[
                    "Uncertainty is conditional on these two trained fits and solver draws.",
                    "Only the fixed sequence tests returned strict success. Other intervals are descriptive.",
                    "Strict requires an unchanged maze with a shortest path. Exact requires the supplied grid.",
                    "Rescues are correct selections when all four protected grids fail under the stated metric.",
                    "Gains and harms versus four use the same reader and first-occurrence rule on the donors.",
                    "Timing covers two actual serial waves and ranking after warmup. Per-layout ms are batch averages.",
                    "Off, swap and marginal reuse linked weights and are sensitivity checks."])


def score(cases, fresh_sha, requests, stage=STAGE, training_root=None):
    require(digest(REGISTERED) == fresh_sha, "wrong registered cohort")
    x, meta = ev.inputs(cases,fresh_sha,0,COUNT//BATCH)
    require(meta["draws"] == fresh.draw_manifest(), "changed draw specification")
    jobs, models, receipts = verify_runs(requests,meta,fresh_sha,stage,training_root)
    # No test answer has been read before every run, hash and partition was checked.
    y = labels(cases,meta,x)
    bank = {metric:np.empty((2,COUNT,len(METHODS),WIDTH),bool) for metric in METRICS}
    choices = np.empty((2,COUNT,len(METHODS)),np.uint8)
    original = np.empty((2,COUNT),np.uint8)
    times = np.empty((2,COUNT//BATCH,len(METHODS),2),float)
    for folder, info, clock in jobs:
        flags, choice, donor = replay(folder,info,x,y)
        i, lo, hi = SEEDS.index(info["seed"]), info["start"], info["stop"]
        for name in METRICS:
            bank[name][i,lo:hi] = flags[name]
        choices[i,lo:hi], original[i,lo:hi] = choice, donor
        times[i,lo//BATCH:hi//BATCH] = clock.transpose(1,0,2)
    result = summarize(bank,choices,original,times)
    result["provenance"] = dict(cohort_sha=fresh_sha, test_sha=meta["test"]["sha256"],
        questions_sha=meta["questions_sha256"], draws_sha=meta["draws"]["schedule_sha256"],
        lock_sha=digest(HERE/"LOCK.md"), training_stage_sha=digest(stage), scorer_sha=digest(__file__),
        evaluator_sha=digest(HERE/"evaluate.py"), models=models, fit_receipts_checked=training_root is not None,
        fit_receipts=receipts, jobs=[info for _,info,_ in jobs])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases",type=Path)
    parser.add_argument("--fresh-sha",required=True)
    parser.add_argument("--run",action="append",nargs=2,metavar=("JOB_DIR","SEALED_SHA"),required=True)
    parser.add_argument("--stage",type=Path,default=STAGE)
    parser.add_argument("--training-root",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    result = score(args.cases,args.fresh_sha,args.run,args.stage,args.training_root)
    raw = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n"
    with args.out.open("x") as stream:
        stream.write(raw)
    print("Paired layouts",result["layouts"],"primary pass",result["primary_pass"],
          "report SHA-256",digest(args.out))


if __name__ == "__main__":
    main()
