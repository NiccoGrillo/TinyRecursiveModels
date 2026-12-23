"""C11 status from the normalized root. Python 3.6+, standard library only.

Read scalar summaries and hash receipts, including every sealed array. Never
deserialize checkpoints or copy grids, Slurm output or local paths to the report.
"""
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess


ROOT = Path("c11")
ARMS = ("solo", "solo_team", "peer", "peer_team")
ACTIVE = ("PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED", "UNKNOWN")
TRAIN = "25f9e39b5aee16967da41ba63b2d1d75cf608c2360d8a1419d827f9859dbafa0"
FOLD_CODE = "85192ea1debb1aa793ec798d8c643f0a4616e99f7b9e86bfa268e714f75d6c80"
TEACHERS = {
    "9834158": "cc21c59448e441d6057df0cebb353522b10736a75f46c35a71ebc9c28b211a0b",
    "9834255": "2691f19f3a75ad3af50ef731c0581c460c55ce335f24527c8f12e9cb69205155",
    "9834261": "8e4556c69ed89b18ab82a3872fa2d4e3e2ca15b5b57d2d3ee5ec1a250de15ff2",
    "9834265": "71db5f660252482178b9453cb5b6742caf546e033edf55598c112d5e3862b979",
}
PARENTS = ":".join(TEACHERS)
STEPS, BATCH, PARAMS = 8000, 12, 105888
FIT_FILES = {"code.txt", "config.json", "audit.json", "trace.json", "progress.json",
             "saved.json", "resume.pt", "final.pt", "done.json"}
SCORE_FILES = {"code.txt", "sealed.json", "aggregate.json", "outcomes.npz"}
COUNTS = ("misses", "native_rescues", "rescues", "gains", "losses", "sole", "sole_lost",
          "hard", "native_hits", "hits", "changed")
VALUES = ("ordinary", "effective", "weight", "mass", "temperature", "rms", "unchanged",
          "active", "peak_share", "between", "grad_norm", "lr", "fit_seconds", "peak_bytes")


class Invalid(ValueError):
    """Fixed safe messages, without raw ledger or file contents."""


def require(ok, message):
    if not ok:
        raise Invalid(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text())


def is_digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def number(v):
    return type(v) in (float, int) and math.isfinite(v)


def receipts(run, item):
    path = run/"receipts.sha256"
    files = {}
    for line in path.read_text().splitlines():
        digest, raw = line.split(maxsplit=1)
        name = raw[1:] if raw.startswith("*") else raw
        require(is_digest(digest) and re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]*", name)
                and name not in files and not (run/name).is_symlink(), "invalid receipt entry")
        files[name] = digest
    needed = FIT_FILES
    if item["arm"] == "score":
        needed = SCORE_FILES | {p.name for p in run.glob("*.npz")}
    require(needed.issubset(files) and files["code.txt"] == item["code"], "incomplete receipts")
    for name, digest in files.items():
        require(sha(run/name) == digest, "file digest mismatch")
    item["receipts"] = sha(path)
    return files


def metadata(run, item):
    if not (run/"config.json").is_file():
        return
    cfg = read(run/"config.json")
    expected = dict(arm=item["arm"], steps=STEPS, batch=BATCH, init_seed=110017,
                    shuffle=110053, train=TRAIN, code=item["code"], teachers=TEACHERS,
                    params=PARAMS, depth=42, stop=39, grad_steps=7, cap=.2)
    require(cfg["identity"] == expected and cfg["training_only"] is True
            and is_digest(cfg["initial"]) and len(cfg["teachers"]) == 4, "fit identity mismatch")
    for row, job, seed in zip(cfg["teachers"], TEACHERS, (701, 709, 719, 727)):
        require(row["job"] == job and row["seed"] == seed and row["weights"] == TEACHERS[job]
                and row["code"] == FOLD_CODE and is_digest(row["frozen"]) and is_digest(row["raw"]),
                "wrong held-out teacher")
    item.update(config=sha(run/"config.json"), initial=cfg["initial"], params=PARAMS,
                batch=BATCH, init_seed=expected["init_seed"], train=TRAIN)
    if not (run/"audit.json").is_file():
        return
    audit = read(run/"audit.json")
    require(all(audit[k] is True for k in ("forward_parity", "zero_parity", "frozen"))
            and audit["initial"] == cfg["initial"] and audit["rms"] < .22
            and all(number(v) and v > 0 for v in (audit["rms"], audit["field_grad"],
                    audit["gen_grad"], audit["shifts"]["1"], audit["shifts"]["39"])),
            "generator preflight failed")
    item.update(audit=sha(run/"audit.json"), field_grad=audit["field_grad"],
                gen_grad=audit["gen_grad"], preflight_rms=audit["rms"],
                initial_shifts=[audit["shifts"]["1"], audit["shifts"]["39"]])


def check_row(row):
    t, window, n = row["step"], row["updates"], row["rows"]
    require(row["stage"] == "train" and row["total"] == STEPS
            and type(t) is int and type(window) is int and type(n) is int
            and 1 <= window <= t <= STEPS and n == BATCH*window, "wrong generator schedule")
    require(all(type(row[k]) is int and 0 <= row[k] <= (4*n if k in COUNTS[-3:] else n)
                for k in COUNTS)
            and row["native_rescues"] + row["hard"] == row["misses"]
            and row["rescues"] - row["native_rescues"] == row["gains"] - row["losses"]
            and row["sole_lost"] <= row["sole"] <= row["native_rescues"]
            and row["sole_lost"] <= row["losses"] <= row["native_rescues"]
            and row["gains"] <= row["hard"], "invalid training counts")
    folds, unique = row["by_fold"], row["distinct_missed"]
    require(len(folds) == len(unique) == 4 and all(len(f) == 4 and
            all(type(v) is int and 0 <= v <= n for v in f) for f in folds)
            and all(type(v) is int and 0 <= v <= 250 for v in unique)
            and list(map(sum, zip(*folds))) == [row[k] for k in ("misses", "hard", "gains", "losses")],
            "invalid fold totals")
    require(all(number(row[k]) and row[k] >= 0 for k in VALUES)
            and all(row[k] > 0 for k in ("rms", "grad_norm", "lr", "fit_seconds", "peak_bytes"))
            and row["rms"] < .22 and max(row["unchanged"], row["peak_share"], row["mass"]) <= 1.00001
            and .9999 <= row["active"] <= 4.0001, "invalid training signals")


def progress(run, item):
    if item["arm"] != "score":
        metadata(run, item)
        item["checkpoint_step"] = 0
        if (run/"saved.json").is_file():
            saved = read(run/"saved.json")
            require(type(saved["step"]) is int and 0 < saved["step"] <= STEPS
                    and sha(run/"resume.pt") == saved["sha256"], "bad restart checkpoint")
            item.update(checkpoint_step=saved["step"], resume=saved["sha256"])
    if not (run/"progress.json").is_file():
        return
    row = read(run/"progress.json")
    t, total = row["step"], row["total"]
    require(type(t) is int and type(total) is int and 0 <= t <= total, "invalid progress counts")
    require(re.fullmatch("[a-zA-Z0-9 _.-]{1,48}", row["stage"]), "invalid stage")
    eta = row.get("eta_minutes")
    require(eta is None or (number(eta) and eta >= 0), "invalid remaining time")
    if item["arm"] != "score":
        require("audit" in item and t >= item["checkpoint_step"], "missing training audit")
        check_row(row)
        trace = read(run/"trace.json")
        # A writer may have just appended another trace row before replacing progress.
        require(trace and (trace[-1] == row or (len(trace) > 1 and trace[-2] == row
                and item["state"] in ACTIVE)), "inconsistent progress")
        item.update({k: row[k] for k in COUNTS + VALUES +
                     ("by_fold", "distinct_missed", "rows", "updates")})
        # A common window across asynchronously reporting arms. These are
        # exact targets on repeated training visits, never deployment scores.
        if t >= 400:
            warm = [v for v in trace if v["step"] <= 400]
            end = 0
            totals = [[0]*4 for _ in TEACHERS]
            for v in warm:
                check_row(v)
                end += v["updates"]
                require(v["step"] == end, "nonconsecutive warmup")
                for dest, counts in zip(totals, v["by_fold"]):
                    for i, count in enumerate(counts):
                        dest[i] += count
            require(end == 400 and all(0 <= g <= h <= m <= 1200 and 0 <= l <= m-h
                    for m, h, g, l in totals), "invalid warmup counts")
            item["warmup_exact"] = dict(through_step=end, visits_per_fold=1200,
                teachers=list(TEACHERS), fields=["misses","hard","gains","losses"], by_fold=totals)
        item["loss"] = row["effective"]
        past = next((v for v in trace if max(20, t-1000) <= v["step"] < t), None)
        if past:
            rate = (row["fit_seconds"] - past["fit_seconds"]) / (t - past["step"])
            require(number(rate) and rate > 0, "invalid training clock")
            item["recent_seconds_per_update"] = rate
            eta = (STEPS-t) * rate / 60
    item.update(stage=row["stage"], step=t, total=total, target=total,
                eta_minutes=eta if item["state"] == "RUNNING" else None)


def verify_fit(run, item, files):
    done = read(run/"done.json")
    trace = read(run/"trace.json")
    step, seconds, distinct = 0, 0., [0]*4
    for row in trace:
        check_row(row)
        step += row["updates"]
        require(step == row["step"] and row["fit_seconds"] > seconds
                and all(a <= b for a, b in zip(distinct, row["distinct_missed"])),
                "nonconsecutive training trace")
        seconds, distinct = row["fit_seconds"], row["distinct_missed"]
    require(item["step"] == item["checkpoint_step"] == done["step"] == step == STEPS
            and item["fit_seconds"] == done["seconds"] == seconds
            and done["job"] == item["id"] and done["arm"] == item["arm"]
            and done["weights"] == files["final.pt"] and item["resume"] == files["resume.pt"]
            and all(done[k] == files[k+".json"] for k in ("config", "audit", "trace"))
            and is_digest(done["ema"]) and done["ema"] != item["initial"]
            and is_digest(done["schedule"]), "incomplete generator")
    item.update(weights=done["weights"], ema=done["ema"], schedule=done["schedule"],
                trace=done["trace"])


def verify_score(run, item, files, parents):
    require(len(parents) == 4 and all(p["verified"] for p in parents), "score parent not verified")
    seal = read(run/"sealed.json")
    result = read(run/"aggregate.json")
    require(seal["job"] == item["id"] and seal["code"] == item["code"] and len(seal["fits"]) == 4
            and result["deployment"] == seal and result["sealed"] == files["sealed.json"]
            and result["outcomes"] == files["outcomes.npz"], "score receipt mismatch")
    for p, f in zip(parents, seal["fits"]):
        require(f["job"] == p["id"] and f["source"] == p["receipts"]
                and f["steps"] == p["step"] and f["seconds"] == p["fit_seconds"]
                and f["initial"] == parents[0]["initial"] and f["schedule"] == parents[0]["schedule"]
                and all(f[k] == p[k] for k in ("arm", "weights", "ema", "initial", "schedule",
                                               "config", "params", "code")), "mismatched fit in score")
    item.update(aggregate=files["aggregate.json"], sealed=files["sealed.json"],
                outcomes=files["outcomes.npz"])


def snapshot():
    entries = [s.split() for s in (ROOT/"requests.txt").read_text().splitlines() if s.strip()]
    require(all(len(s) == 5 and re.fullmatch("[0-9]+", s[0])
                and re.fullmatch("c11(fit|score)[1-9][0-9]*", s[1])
                and s[2] in ARMS+("score",) and re.fullmatch("[0-9]+(:[0-9]+){3}", s[3])
                and s[4] in ("300", "540") for s in entries), "invalid C11 ledger")
    ids = [row[0] for row in entries]
    require(len(set(ids)) == len(ids), "duplicate job id")
    records = {}
    if ids:
        columns = "JobIDRaw,JobName,State,ElapsedRaw,TimelimitRaw,Start,End,ExitCode"
        raw = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", ",".join(ids),
                                       "-o", columns], universal_newlines=True)
        for line in raw.splitlines():
            if line.strip():
                row = line.split("|")
                records[row[0]] = row[1:8]
    items = {}
    for job, tag, arm, parent, minutes in entries:
        score = arm == "score"
        run, src = ROOT/"jobs"/job, ROOT/"src"/tag
        item = dict(id=job, tag=tag, version=tag, arm=arm, parent=parent, parents=parent,
                    limit=int(minutes), minutes=int(minutes), verified=False,
                    aggregate=None, receipts=None, code=None, state="UNKNOWN", seconds=0,
                    start=None, end=None, exit=None, stage="starting", step=0,
                    total=0 if score else STEPS, target=0 if score else STEPS,
                    eta_minutes=None, eta_scope="current stage" if score else "training")
        try:
            if job in records:
                name, state, seconds, limit, start, end, exitcode = records[job]
                state = state.split()[0].strip("+")
                item.update(state=state, seconds=int(seconds), start=start, exit=exitcode,
                            end=None if state in ACTIVE else end,
                            stage="queued" if state == "PENDING" else "starting")
                require(name == "ph-c11-"+arm and minutes == limit and item["seconds"] >= 0,
                        "unexpected Slurm name or limit")
            item["code"] = sha(src/"hashes.txt")
            if score:
                parents = [items.get(i, {}) for i in parent.split(":")]
                require(tag.startswith("c11score") and minutes == "300"
                        and tuple(p.get("arm") for p in parents) == ARMS, "wrong score parents")
                fit_code = sha(src/"fit.txt")
                require(all(p["code"] == fit_code for p in parents), "different fit stage")
            else:
                require(tag.startswith("c11fit") and parent == PARENTS and minutes == "540",
                        "wrong fit request")
            if (run/"code.txt").is_file():
                require(sha(run/"code.txt") == item["code"], "job source changed")
            progress(run, item)
            if item["state"] == "COMPLETED":
                require(item["exit"] == "0:0", "unexpected completion exit")
                files = receipts(run, item)
                if score:
                    verify_score(run, item, files, parents)
                else:
                    verify_fit(run, item, files)
                item.update(verified=True, stage="complete")
                item["step"] = item["target"] = item["total"] = item["total"] or 1
        except Invalid as exc:
            item["error"] = str(exc)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError):
            item["error"] = "missing or malformed C11 record"
        items[job] = item
    jobs = [items[i] for i in ids]
    elapsed = sum(j["seconds"] for j in jobs)
    ceiling = sum(j["minutes"]*60 for j in jobs)
    active = [j for j in jobs if j["state"] in ACTIVE]
    remaining = sum(max(0, j["minutes"]*60-j["seconds"]) for j in active)
    budget = dict(elapsed_gpu_hours=round(elapsed/3600, 4), requested_max_hours=round(ceiling/3600, 4),
                  outstanding_max_hours=round(remaining/3600, 4), active_requests=len(active))
    return dict(checked=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                jobs=jobs, budget=budget)


if __name__ == "__main__":
    print(json.dumps(snapshot(), allow_nan=False))
