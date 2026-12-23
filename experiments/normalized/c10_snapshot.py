"""From the normalized root, emit C10 scalar telemetry and verified file digests.

Standard-library only, including Python 3.6. Never deserialize model state,
candidate arrays or optimizer checkpoints, or emit raw configuration paths.
"""
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess


ROOT = Path("c10")
ARMS = ("static", "board", "codes", "slots")
ACTIVE = ("PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED", "UNKNOWN")
TRAIN = "25f9e39b5aee16967da41ba63b2d1d75cf608c2360d8a1419d827f9859dbafa0"
STEPS = 50000
FIT_FILES = {"code.txt", "c10.json", "gradients.json", "metrics.jsonl", "progress.json",
             "checkpoints.json", "optimizer.pt", "done.json"}
STAGES = tuple(range(5000, STEPS+1, 5000))
FIT_FILES.update("gen-%d.pt"%n for n in STAGES)
SCORE_FILES = {"code.txt", "sealed.json", "aggregate.json"}
ANCHOR = "9772335"
STATUS = "79fab1487ab2febe5a783a0c311adffbe17ec61c56f1b3831ddf7b4161b7e440"
EXPORT = "f65a8f014fe94b2a2946976d2b48def0767028487506ab71d3bec356556a48eb"


class Invalid(ValueError):
    """Fixed safe messages, with no ledger, file or job-log content."""


def require(ok, message):
    if not ok:
        raise Invalid(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def is_digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}",value) is not None


def number(value):
    return type(value) in (float,int) and math.isfinite(value)


def receipts(run, item):
    path = run/"receipts.sha256"
    files = {}
    for line in path.read_text().splitlines():
        digest, raw = line.split(maxsplit=1)
        name = Path(raw.lstrip("*"))
        require(is_digest(digest) and not name.is_absolute() and ".." not in name.parts
                and name.as_posix() not in files, "invalid receipt entry")
        files[name.as_posix()] = digest
    needed = SCORE_FILES if item["arm"] == "score" else FIT_FILES
    require(needed.issubset(files) and files["code.txt"] == item["code"], "incomplete receipts")
    for name,digest in files.items():
        require(sha(run/name) == digest, "file digest mismatch")
    item["receipts"] = sha(path)
    return files


def metadata(run, item):
    info = read(run/"c10.json")
    if not info:
        return
    identity = dict(arm=item["arm"], seed=17, init_seed=1017017, train=TRAIN, anchor=ANCHOR,
                    status=STATUS, solver=EXPORT, rows=64, steps=STEPS, interval=5000, code=item["code"])
    counts = dict(native=1773064, extra=46976, total=1820040)
    require(info["identity"] == identity and info["job"] == item["id"]
            and info["training_only"] is True and info["parameters"] == counts
            and is_digest(info["initial"]) and set(info["anchors"]) == set(map(str,STAGES))
            and all(is_digest(h) for h in info["anchors"].values()), "fit identity mismatch")
    item.update(identity=identity, seed=17, parameters=counts, initial=info["initial"])
    gradients = read(run/"gradients.json")
    if gradients:
        require(len(gradients) == 15 and all(number(g) and g>0 for g in gradients.values()),
                "inactive or missing generator gradient")
        item["first_gradient_range"] = [min(gradients.values()),max(gradients.values())]


def progress(run, item):
    data = read(run/"progress.json")
    if item["arm"] != "score":
        checkpoints = read(run/"checkpoints.json")
        require(set(checkpoints)==set(map(str,STAGES[:len(checkpoints)])), "nonconsecutive stages")
        item["checkpoint_step"] = max([0]+[int(k) for k in checkpoints])
        for k,q in checkpoints.items():
            require(sha(run/("gen-%s.pt"%k))==q["sha"] and is_digest(q["anchor"])
                    and is_digest(q["ema"]), "bad stage receipt")
        if checkpoints:
            item["latest_checkpoint"] = checkpoints[str(item["checkpoint_step"])]
        if data:
            step,window = data["step"],data["window"]
            require(data["seed"]==17 and data["total_steps"]==STEPS and 1<=step<=STEPS
                    and (step==1 or step%100==0) and window=={1:1,100:99}.get(step,100)
                    and data["anchor_step"]==((step-1)//5000+1)*5000, "wrong generator schedule")
            require(len(data["halted"])==len(data["solved"])==4
                    and all(type(h) is int and type(s) is int and 0<=s<=h<=16*window
                            for h,s in zip(data["halted"],data["solved"])), "invalid training counts")
            keys=("loss","lr","grad_norm","fit_seconds","peak_bytes","updates_per_s","anchor_step")
            require(all(number(data[k]) and data[k]>0 for k in keys)
                    and all(number(v) and v>=0 for v in data["codes"].values()), "training metrics")
            item.update({k:data[k] for k in keys})
            item.update(stage="train",step=step,codes=data["codes"],roles=dict(
                        window=window,halted=data["halted"],solved=data["solved"]))
    else:
        stage = data.get("stage",item["stage"])
        require(re.fullmatch(r"[a-zA-Z0-9 _.-]+",stage), "invalid score stage")
        item.update(stage=stage, step=data.get("step",0), total=data.get("total",0))
    require(type(item["step"]) is int and type(item["total"]) is int and
            0 <= item["step"] <= item["total"], "invalid progress counts")
    item["target"] = item["total"]
    if item["state"] == "RUNNING" and data.get("eta_minutes") is not None:
        eta = data["eta_minutes"]
        require(number(eta) and eta >= 0, "invalid remaining time")
        item["eta_minutes"] = eta
        if item["arm"] != "score":
            # Use up to 1,000 recent updates. Exclude first-step compilation.
            log = run/"metrics.jsonl"
            history = []
            if log.is_file():
                for raw in log.read_text().splitlines():
                    if raw.endswith("}"):
                        row = json.loads(raw)
                        if max(100,item["step"]-1000)<=row["step"]<item["step"]:
                            history.append(row)
            item["eta_minutes"] = None
            if history:
                past = history[0]
                seconds = (data["fit_seconds"]-past["fit_seconds"])/(item["step"]-past["step"])
                require(number(seconds) and seconds>0, "invalid training clock")
                item["recent_seconds_per_update"] = seconds
                item["eta_minutes"] = seconds*(STEPS-item["step"])/60


def verify_fit(run, item, files):
    done = read(run/"done.json")
    metadata_at_start = read(run/"c10.json")
    checks = read(run/"checkpoints.json")
    require(item["checkpoint_step"]==item["step"]==done["step"]==STEPS
            and done["checkpoints"]==checks and all(done[k]==v for k,v in metadata_at_start.items())
            and item.get("first_gradient_range") and done["progress"]==files["progress.json"]
            and done["gradient"]==files["gradients.json"],"incomplete generator")
    for step in STAGES:
        q = checks[str(step)]
        require(q["sha"]==files["gen-%d.pt"%step] and is_digest(q["anchor"])
                and is_digest(q["ema"]), "bad stage receipt")
    item.update(weights=checks[str(STEPS)]["sha"], ema=checks[str(STEPS)]["ema"],
                final_anchor=checks[str(STEPS)]["anchor"])


def snapshot():
    entries = [s.split() for s in (ROOT/"requests.txt").read_text().splitlines() if s.strip()]
    require(all(len(s)==5 and s[0].isdigit() and re.fullmatch(r"c10(fit|score)[1-9][0-9]*",s[1])
                and s[2] in ARMS+("score",) and re.fullmatch(r"[0-9:]+",s[3]) and s[4].isdigit()
                for s in entries), "invalid C10 ledger")
    by_id = {s[0]:s for s in entries}
    require(len(by_id)==len(entries), "duplicate job id")
    records = {}
    if entries:
        columns = "JobIDRaw,JobName,State,ElapsedRaw,TimelimitRaw,Start,End,ExitCode"
        raw = subprocess.check_output(["sacct","-X","-n","-P","-j",",".join(s[0] for s in entries),
                                       "-o",columns], universal_newlines=True)
        for line in raw.splitlines():
            if line.strip():
                row = line.split("|")
                records[row[0]] = row[1:8]
    items = []
    for job,tag,arm,parent,minutes in entries:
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
                name,state,seconds,limit,start,end,exitcode = records[job]
                state = state.split()[0].strip("+")
                item.update(state=state, seconds=int(seconds), start=start, exit=exitcode,
                            end=None if state in ACTIVE else end,
                            stage="queued" if state=="PENDING" else "starting")
                require(name == "ph-c10-"+arm and minutes == limit, "unexpected Slurm name or limit")
            item["code"] = sha(src/"hashes.txt")
            if score:
                ids = parent.split(":")
                require(tag.startswith("c10score") and minutes=="240" and
                        tuple(by_id[i][2] for i in ids) == ARMS, "wrong score parents")
                fit_code = sha(src/"fit.txt")
                require(all(sha(ROOT/"src"/by_id[i][1]/"hashes.txt") == fit_code for i in ids),
                        "score references a different fit stage")
            else:
                require(tag.startswith("c10fit") and parent==ANCHOR and minutes=="540", "wrong fit request")
            if (run/"code.txt").is_file():
                require(sha(run/"code.txt") == item["code"], "job source changed")
            progress(run,item)
            if not score:
                metadata(run,item)
            if item["state"] == "COMPLETED":
                require(item["exit"]=="0:0", "unexpected completion exit")
                files = receipts(run,item)
                if score:
                    require(all(any(j["id"]==i and j["verified"] for j in items) for i in ids),
                            "score parent not verified")
                    item.update(aggregate=files["aggregate.json"],sealed=files["sealed.json"])
                else:
                    verify_fit(run,item,files)
                item.update(verified=True, stage="complete")
                item["step"] = item["target"] = item["total"] = item["total"] or 1
        except Invalid as exc:
            item["error"] = str(exc)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError):
            item["error"] = "missing or malformed C10 record"
        items.append(item)
    # Every request is one GH200. Elapsed excludes time spent pending.
    elapsed = sum(j["seconds"] for j in items)
    ceiling = sum(j["minutes"]*60 for j in items)
    remaining = sum(max(0,j["minutes"]*60-j["seconds"]) for j in items if j["state"] in ACTIVE)
    budget = dict(elapsed_gpu_hours=round(elapsed/3600,4),requested_max_hours=round(ceiling/3600,4),
                  outstanding_max_hours=round(remaining/3600,4),
                  active_requests=sum(j["state"] in ACTIVE for j in items))
    return dict(checked=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                jobs=items, budget=budget)


if __name__ == "__main__":
    print(json.dumps(snapshot(), allow_nan=False))
