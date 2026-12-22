"""From the normalized root, emit C9 scalar telemetry and verified file digests.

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


ROOT = Path("c9")
ARMS = ("split17", "split53", "split107", "tied17")
ACTIVE = ("PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED", "UNKNOWN")
TRAIN = "25f9e39b5aee16967da41ba63b2d1d75cf608c2360d8a1419d827f9859dbafa0"
STEPS = 50000
FIT_FILES = {"code.txt", "c9.json", "frozen.json", "status.json", "roles.json",
             "metrics.jsonl", "progress.json", "resume.pt", "solver.pth", "done.json"}
SCORE_FILES = {"code.txt", "sealed.json", "aggregate.json"}
SEEDS = dict(zip(ARMS, (17, 53, 107, 17)))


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
    info = read(run/"c9.json")
    if not info:
        return
    arm = item["arm"]
    split = arm.startswith("split")
    seed = SEEDS[arm]
    identity = dict(arm=arm, seed=seed, other_seed=810000+seed, train=TRAIN,
                    split=split, schedule="native",
                    rows=64, steps=STEPS, code=item["code"])
    require(info["identity"] == identity and info["job"] == item["id"]
            and info["training_only"] is True, "fit identity mismatch")
    item["identity"] = identity
    if "parameters" in info:
        extra = 524288 if split else 0
        counts = dict(total=1773064+extra, native=1773064, extra=extra,
                      shared=1773064-extra, per_role=extra)
        a,b = info["initial_a"],info["initial_b"]
        require(counts == info["parameters"] and is_digest(a) and is_digest(b)
                and (a != b) == split, "unexpected role initialization")
        item.update(parameters=counts, initial_a=a, initial_b=b)
    if "first_gradient_norms" in info:
        gradients = info["first_gradient_norms"]
        names = {"model.inner.level.energy.layers.%d.%s.%s" % (layer,proj,param)
                 for layer in (0,1) for proj in ("self_attn.o_proj","mlp.down_proj")
                 for param in (("weight","other") if split else ("weight",))}
        require(set(gradients) == names and all(number(v) and v > 0 for v in gradients.values()),
                "invalid first role gradients")
        item["first_gradient_norms"] = gradients


def progress(run, item):
    data = read(run/"progress.json")
    score = item["arm"] == "score"
    if not score:
        seed = item["seed"] = SEEDS[item["arm"]]
        status = read(run/"status.json")
        roles = read(run/"roles.json")
        if roles:
            step, window = roles["step"], roles["window"]
            halted, solved = roles["halted"], roles["solved"]
            # The first diagnostic is at update 1, the next spans 2..100.
            require(type(step) is int and 0 < step <= STEPS and (step==1 or step%100==0)
                    and type(window) is int and window == {1:1, 100:99}.get(step,100)
                    and len(halted) == len(solved) == 2
                    and all(type(n) is int and type(s) is int and 0 <= s <= n <= 32*window
                            for n,s in zip(halted,solved)), "invalid role diagnostics")
            item["roles"] = dict(step=step, window=window, halted=halted, solved=solved)
        if status:
            require(status["seed"] == seed and status["total_steps"] == STEPS, "wrong fit progress")
        if data:
            require(data["seed"] == seed and data["total_steps"] == STEPS, "wrong fit schedule")
            for key in ("loss","lr","halted_train_exact","updates_per_s","fit_seconds","peak_bytes"):
                if key in data:
                    require(data[key] is None or number(data[key]), "invalid training metric")
                    item[key] = data[key]
        item["checkpoint_step"] = max([0] + [int(t) for t in status.get("checkpoints",{})])
        item["step"] = max(status.get("step",0),data.get("step",0))
        if item["step"]:
            item["stage"] = "train"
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


def verify_fit(run, item, files):
    done = read(run/"done.json")
    status = read(run/"status.json")
    frozen = read(run/"frozen.json")
    roles = done["roles"]
    require(item["checkpoint_step"] == STEPS and read(run/"progress.json")["step"] == STEPS,
            "incomplete final training progress")
    require(all(done[k] == item[k] for k in ("identity","parameters","first_gradient_norms",
                                              "initial_a","initial_b"))
            and done["training_only"] is True and done["job"] == item["id"]
            and done["step"] == status["step"] == item["roles"]["step"] == STEPS
            and status["completed"] is True and status["state"] == "completed"
            and done["solver"] == status["solver_sha"] == files["solver.pth"]
            and status["resume_sha"] == status["checkpoints"][str(STEPS)] == files["resume.pt"]
            and files["frozen.json"] == status["frozen_sha"]
            and files["status.json"] == done["status"], "invalid final solver identity")
    require(frozen["identity"]["seed"] == item["seed"] and frozen["identity"]["train"] == TRAIN
            and frozen["identity"]["preset"] == "train/maze_hard_fast"
            and frozen["initial_step"] == 0 and frozen["resume_sha"] is None
            and frozen["training_only"] is True and frozen["check_only"] is False
            and frozen["config"]["eval_interval_steps"] is None, "invalid training provenance")
    require(set(roles) == {"a","b"} and all(is_digest(h) for h in roles.values())
            and (roles["a"] != roles["b"]) == item["arm"].startswith("split"),
            "invalid final role digests")
    item.update(weights=files["solver.pth"], final_roles=roles)


def snapshot():
    entries = [s.split() for s in (ROOT/"requests.txt").read_text().splitlines() if s.strip()]
    require(all(len(s)==5 and s[0].isdigit() and re.fullmatch(r"c9(fit|score)[1-9][0-9]*",s[1])
                and s[2] in ARMS+("score",) and re.fullmatch(r"[0-9:]+",s[3]) and s[4].isdigit()
                for s in entries), "invalid C9 ledger")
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
                require(name == "ph-c9-"+arm and minutes == limit, "unexpected Slurm name or limit")
            item["code"] = sha(src/"hashes.txt")
            if score:
                ids = parent.split(":")
                require(tag.startswith("c9score") and minutes=="240" and
                        tuple(by_id[i][2] for i in ids) == ARMS, "wrong score parents")
                fit_code = sha(src/"fit.txt")
                require(all(sha(ROOT/"src"/by_id[i][1]/"hashes.txt") == fit_code for i in ids),
                        "score references a different fit stage")
            else:
                require(tag.startswith("c9fit") and parent==str(SEEDS[arm]) and minutes=="540", "wrong fit request")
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
            item["error"] = "missing or malformed C9 record"
        items.append(item)
    return dict(checked=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                jobs=items)


if __name__ == "__main__":
    print(json.dumps(snapshot(), allow_nan=False))
