"""Audit routing, prediction quality and deployed outcomes from compact Isambard records."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..conditional_paths.checks import require
from ..conditional_paths.report import read, sha
from ..live_budget import report as live
from ..live_budget.report import (BATCH, EXTEND, N, READER_SEEDS, FIT, RECEIPT, SCORER,
                                  contrast, rates, allocate, METRICS)
from .priority import FEATURES, STATS, METHODS, ROUTES, PENALTIES, RARE, FOLDS

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE/"evidence"
BANK = "9673365"
DIGEST = "90af5c665c3519a435eed989103ce7ae3dbf57badfc1f6e326cee8e8c1a384c6"
ROOTS = {17: 15100017, 53: 15100053}
TABLE = "92db265f3cae4edfa0a431a35ff0efe8875aad52ff02cb0cb70c821e91076af6"
REPS = 24


def code():
    mapping = live.code()
    for name in ("value.py", "priority.py", "rollout.py", "value.slurm", "VALUE.md"):
        mapping[name] = sha(HERE/name)
    mapping["value.json"] = sha(EVIDENCE/"fresh.json")
    return mapping


def jobs(folder):
    with (folder/"allocation.psv").open(newline="") as src:
        entries = list(csv.DictReader(src, delimiter="|"))
    records = {e["JobIDRaw"]: e for e in entries}
    require(len(entries) == len(records), "duplicate accounting record")
    selected, total, failed = {}, 0, []
    for line in (folder/"jobs.txt").read_text().splitlines():
        job, _, limit, stage, key = line.split()
        require(stage == "value" and job.isdecimal() and job in records, "request mismatch")
        row = records.pop(job)
        seeds = tuple(ROOTS) if key == "both" else (int(key),)
        require(all(seed in ROOTS for seed in seeds) and
                int(row["TimelimitRaw"]) == int(limit) <= 540, "job limit")
        elapsed = int(row["ElapsedRaw"])
        require(0 <= elapsed <= int(limit)*60 + 60, "elapsed time exceeds reservation")
        total += elapsed
        if row["State"].split()[0] in ("FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY"):
            failed.append(dict(job=job, seconds=elapsed, state=row["State"]))
            continue
        require(all(seed not in selected for seed in seeds) and
                row["State"] == "COMPLETED" and row["ExitCode"] == "0:0"
                and elapsed > 0 and "gres/gpu=1" in row["AllocTRES"].split(","), "invalid execution")
        for seed in seeds:
            selected[seed] = (job, elapsed)
    require(not records and set(selected) == set(ROOTS), "missing or unaccounted solver")
    return selected, total, failed


def replay(f, policy):
    """NumPy recomputation independent of the inference implementation."""
    probabilities = []
    for name in STATS:
        fit = policy[name]
        mu, std, beta = [np.asarray(fit[key]) for key in ("center", "std", "beta")]
        require(mu.shape == std.shape == (len(FEATURES),) and beta.shape == (len(FEATURES)+1,)
                and (std > 0).all(), "invalid coefficient shapes")
        z = np.clip((f.astype(float)-mu)/std, -5., 5.)
        logits = (z*beta[1:]).sum(1)+beta[0]
        probabilities.append(1./(1.+np.exp(-logits.clip(-600, 600))))
    return np.stack(probabilities, axis=-1)


def validate(a, policies, n=N):
    b = (n, len(METHODS), 4)
    shape = dict(choice=(b, np.uint8), route=((n, 4, 4), bool), features=((n, 4, len(FEATURES)), np.float32),
                 probs=((n, 4, 3), np.float64), priority=((n, 4, 4), np.float64),
                 compact_drift=((n, 4, 4), bool), distinct_calls=((n,), np.uint8))
    shape.update({k: (b, bool) for k in METRICS})
    require(n > 0 and n % BATCH == 0 and set(a) == set(shape), "incomplete records")
    for key, (dims, dtype) in shape.items():
        require(a[key].shape == dims and a[key].dtype == dtype and np.isfinite(a[key]).all(),
                "invalid array "+key)
    require(not (a["exact"] & ~a["strict"]).any() and not (a["strict"] & ~a["shortest"]).any(),
            "inconsistent scoring")
    f, p = a["features"], a["probs"]
    require(len(policies) == 4 and (p >= 0.).all() and (p <= 1.).all(), "invalid probability")
    want = np.stack([replay(f[:, j], model) for j, model in enumerate(policies)], 1)
    require(np.allclose(p, want, atol=1e-12, rtol=1e-12), "forecast mismatch")
    risk, rescue, harm = np.moveaxis(p, 2, 0)
    value = risk*rescue - (1.-risk)*harm
    expected = np.stack((value, risk, -f[:, :, 0], f[:, :, 3]), 1)
    require(np.allclose(a["priority"], expected, atol=1e-12, rtol=1e-12), "wrong priority")
    require((f[:, :, 3] == f[:, :1, 3]).all(), "minimum energy varies with reader")
    require((a["choice"][:, 0] < 8).all() and (a["choice"] < 24).all(), "unavailable choice")
    for i, method in enumerate(ROUTES):
        used, drift = a["route"][:, i], a["compact_drift"][:, i]
        require(np.array_equal(allocate(-a["priority"][:, i]), used), "route mismatch "+method)
        require(not (drift & ~used).any(), "unrouted drift")
        for key in (*METRICS, "choice"):
            require(not ((a[key][:, i+2] != a[key][:, 0]) & ~used).any(), "halted choice changed")
        for key in METRICS:
            require(not ((a[key][:, i+2] != a[key][:, 1]) & used & ~drift).any(),
                    "compact outcome changed without a grid change")
    for j in range(0, n, BATCH):
        calls = np.unique(a["route"][j:j+BATCH].reshape(BATCH, -1), axis=1).shape[1]
        require((a["distinct_calls"][j:j+BATCH] == calls).all(), "incorrect continuation sharing")


def load(folder, seed, job, seconds, expected):
    folder = folder/"jobs"/job
    if (folder/str(seed)/job).is_dir():
        folder = folder/str(seed)/job
    env = read(folder/"environment.json")
    require(env["seed"] == 451687 and "GH200" in env["gpu"], "device or startup seed")
    obj = read(folder/"score.json")
    require((obj["job"], obj["seed"], obj["root"], obj["solver_sha"]) ==
            (job, seed, ROOTS[seed], live.SOLVERS[seed][1]), "solver identity")
    require(obj["code"] == expected and obj["scorer"] == SCORER and obj["table"] == TABLE,
            "source, scorer or test digest")
    require((obj["batch"], obj["continued"], obj["n"], obj["methods"], obj["routes"], obj["readers"]) ==
            (BATCH, EXTEND, N, list(METHODS), list(ROUTES), list(READER_SEEDS)), "order")
    fits = HERE.parent/"history_control"/"evidence"/"jobs"/FIT/"done.json"
    bank = HERE.parent/"answer_archive"/"evidence"/"jobs"/BANK/"summary.json"
    require(sha(fits) == obj["fit_sha"] == RECEIPT and obj["fit"] == FIT
            and sha(bank) == obj["bank_sha"] == DIGEST and obj["bank"] == BANK, "fit identity")
    hashes = {str(f["seed"]): f["ema_sha"] for f in read(fits)["fits"]
              if f["arm"] == "private" and f["steps"] == 9600}
    require(obj["ema"] == hashes and len(hashes) == 4, "wrong reader checkpoints")
    require(obj["policy_sha"] == sha(folder/"policy.json"), "policy digest")
    policy = read(folder/"policy.json")
    policies = policy.pop("policies")
    require(policy == dict(reader_fit=FIT, receipt=RECEIPT, ema=hashes, seeds=list(READER_SEEDS),
                           bank=BANK, bank_sha=DIGEST, features=list(FEATURES), components=list(STATS),
                           penalties=list(PENALTIES), rare=RARE, folds=FOLDS), "wrong fit protocol")
    for q in policies:
        wrong = q["wrong"]["positives"]
        require([q[k]["n"] for k in STATS] == [16384, wrong, 16384-wrong], "training cohorts")
        for c in q.values():
            n, pos = c["n"], c["positives"]
            require(0 <= pos <= n, "invalid target")
            if min(pos, n-pos) < RARE:
                require(c["penalty"] is None and not np.asarray(c["beta"][1:]).any()
                        and np.isclose(c["beta"][0], np.log((pos+.5)/(n-pos+.5))), "rare fallback")
            else:
                ll = np.asarray(c["heldout_nll"])
                require(ll.shape == (len(PENALTIES),) and np.isfinite(ll).all()
                        and c["penalty"] == PENALTIES[ll.argmin()], "ridge selection")
    require(obj["audit"]["seed"] == ROOTS[seed]+100000 and obj["audit"]["native"] is True
            and obj["audit"]["standalone"] == list(METHODS), "startup parity")
    for file, key in (("groups", "groups_sha"), ("selections", "selections_sha"), ("private", "grids_sha")):
        path = folder/(file+".npz")
        require(len(bytes.fromhex(obj[key])) == 32, "invalid file digest")
        if file == "groups" or path.exists():
            require(sha(path) == obj[key], "changed "+file)
    require(0 < obj["seconds"]+obj["train_seconds"] <= seconds+2
            and obj["train_seconds"] > 0 and obj["peak_bytes"] > 0, "bad timing")
    with np.load(folder/"groups.npz", allow_pickle=False) as rec:
        a = dict(rec)
    validate(a, policies)
    if (folder/"selections.npz").exists():
        with np.load(folder/"selections.npz", allow_pickle=False) as f:
            require(set(f.files) == set(a)-set(METRICS) and
                    all(np.array_equal(a[k], f[k]) for k in f), "pre-label receipts changed")
    return a, obj, policies


def losses(p, y):
    if not len(p):
        return None
    clipped = p.clip(1.e-12, 1.-1.e-12)
    return dict(n=len(p), successes=int(y.sum()), predicted=float(p.mean()), actual=float(y.mean()),
                brier=float(np.square(p-y).mean()),
                log_loss=float(-np.where(y, np.log(clipped), np.log1p(-clipped)).mean()))


def calibration(a, policies):
    s, l = a["strict"][:, 0], a["strict"][:, 1]
    d = l.astype(float) - s
    risk, rescue, harm = a["probs"].transpose(2, 0, 1)
    def base(q, key):
        return (q[key]["positives"]+.5)/(q[key]["n"]+1.)
    r0 = np.array([base(q, STATS[1]) for q in policies])
    h0 = np.array([base(q, STATS[2]) for q in policies])
    const = risk*r0 - (1.-risk)*h0
    g = a["priority"][:, 0]
    return dict(wrong=losses(risk.ravel(), (~s).ravel()), rescue=losses(rescue[~s], l[~s]),
                harm=losses(harm[s], ~l[s]), observed_gain=float(d.mean()), predicted_gain=float(g.mean()),
                gain_mse=float(np.square(d-g).mean()), risk_only_mse=float(np.square(d-const).mean()),
                by_priority={name: dict(
                    mean_predicted_gain=float(g[a["route"][:, i]].mean()),
                    mean_full_size_gain=float(d[a["route"][:, i]].mean()),
                    shared_slots=int((a["route"][:, 0] & a["route"][:, i]).sum()),
                    selected_slots=int(a["route"][:, i].sum()),
                    changed_returned_grids=int(a["compact_drift"][:, i].sum()))
                    for i, name in enumerate(ROUTES)})


def metric(data, key):
    flags = np.stack([a[key] for a in data])
    y = {method: flags[:, :, i] for i, method in enumerate(METHODS)}
    mask = np.stack([a["route"] for a in data])
    pairs = [("gain", rival) for rival in METHODS if rival != "gain"]
    for i, name in enumerate(ROUTES):
        y["replay_"+name] = np.where(mask[:, :, i], y["full"], y["short"])
        pairs.append((name, "replay_"+name))
        if name != "gain":
            pairs.append((name, "short"))
    # Hindsight and uniform use full-size potential outcomes only.
    delta = (y["full"].astype(float)-y["short"])
    oracle = np.sort(delta.reshape(len(data), -1, BATCH, 4), axis=2)[:, :, -EXTEND:]
    return dict(accuracy={name: rates(v) for name, v in y.items()},
                contrasts={a+"-"+b: contrast(y[a], y[b]) for a, b in pairs},
                replay_uniform_expected_pct=float(100*(y["short"].mean()+delta.mean()*EXTEND/BATCH)),
                replay_oracle_pct=float(100*(y["short"].mean()+oracle.mean()*EXTEND/BATCH)))


def timing(stats):
    out = {}
    require(set(stats) == set(METHODS), "incomplete benchmark")
    for key in METHODS:
        t = np.asarray(stats[key]["seconds"])
        peak = np.asarray(stats[key]["extra_bytes"])
        require(t.shape == peak.shape == (REPS,) and np.isfinite(t).all() and (t > 0).all()
                and (peak > 0).all(), "timing")
        out[key] = dict(ms_per_layout=float(t.mean()*1000/BATCH),
                        layouts_per_second=float(BATCH/t.mean()),
                        p95_batch_ms=float(np.quantile(t, .95)*1000), peak_bytes=int(peak.max()))
    return out


def passes(row):
    return (row["low_pp"] is not None and row["low_pp"] > 0 and
            min(row["reader_pp"]+row["solver_pp"]) > 0)


def report(folder):
    selected, total, failed = jobs(folder)
    rows = [load(folder, seed, *selected[seed], code()) for seed in ROOTS]
    data, info, models = zip(*rows, strict=True)
    metrics = {k: metric(data, k) for k in METRICS}
    gates = {k: passes(metrics["strict"]["contrasts"]["gain-"+k]) for k in ROUTES[1:]}
    job_records = {}
    for seed, a, obj, policy in zip(ROOTS, data, info, models, strict=True):
        job_records[seed] = dict(job=obj["job"], reservation_elapsed_seconds=selected[seed][1],
                                 train_seconds=obj["train_seconds"], scoring_seconds=obj["seconds"],
                                 timing=timing(obj["timing"]), calibration=calibration(a, policy),
                                 policy_sha=obj["policy_sha"], distinct_calls=int(a["distinct_calls"][::BATCH].sum()))
    return dict(metrics=metrics, gates=gates, primary_pass=gates["risk"], practical_pass=all(gates.values()),
                primary=metrics["strict"]["contrasts"]["gain-risk"], jobs=job_records, total_gpu_seconds=total,
                failed_attempts=failed, n=N, batches=N//BATCH, reader_seeds=READER_SEEDS,
                policy_bytes_equal=info[0]["policy_sha"] == info[1]["policy_sha"],
                descents={k: {"short": 336, "full": 1344}.get(k, 651) for k in METHODS},
                notes=["Each deployment uses one reader, with repeated layouts across solver and reader fits.",
                       "Intervals resample 512 whole batches jointly across fits with 20,000 draws.",
                       "Null intervals indicate no observed variation, not equivalence.",
                       "Uniform and oracle refer to the full-size replay only. Live results use compact decisions.",
                       "Training uses the reader's original training set again. Held-out layouts are new.",
                       "Calibration is measured against full-size paired endings, not a random subset of continuations."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    args = parser.parse_args()
    result = report(args.evidence)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False, sort_keys=True)+"\n")
    print("gain minus matched risk", result["primary"], result["gates"])
