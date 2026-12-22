"""Run from the standardized Isambard root. Export only W1 progress and receipts."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path("width")
ACTIVE = ("PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED", "UNKNOWN")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def manifest(path):
    files = {}
    for line in path.read_text().splitlines():
        digest, raw = line.split(maxsplit=1)
        name = Path(raw.lstrip("*"))
        require(not name.is_absolute() and ".." not in name.parts and name.as_posix() not in files,
                "invalid receipt name")
        files[name.as_posix()] = digest
    return files


def verify(run, item):
    """Check all sealed outputs, streaming hashes without deserializing predictions."""
    receipt = run/"receipts.sha256"
    files = manifest(receipt)
    score = item["arm"] == "score"
    required = ({"code.txt", "sealed.json", "timing.json", "aggregate.json"} if score else
                {"code.txt", "done.json", "trained.sha256", "final.pt", "bank/sealed.json",
                 *("bank/panel-%d.npz" % i for i in range(3))})
    require(required <= files.keys() and files["code.txt"] == item["code"], "incomplete receipts")
    for name, digest in files.items():
        require(sha(run/name) == digest, "receipt mismatch for " + name)
    if score:
        item.update(aggregate=files["aggregate.json"], sealed=files["sealed.json"], timing=files["timing.json"])
    else:
        done = read(run/"done.json")
        sealed = read(run/"bank"/"sealed.json")
        trained = manifest(run/"trained.sha256")
        require(trained == {k:files[k] for k in ("code.txt","done.json","final.pt")}
                and done["job"] == sealed["job"] == item["id"]
                and done["code"] == sealed["code"] == item["code"]
                and done["step"] == 9600 and "seed"+str(done["seed"]) == item["arm"]
                and done["solver_job"] == item["parent"] and done["sha256"] == files["final.pt"]
                and done["clock"] == "blind" and done["training_only"] is True,
                "fit receipt identity mismatch")
        require(sealed["panels"] == [dict(repeat=i,sha256=files["bank/panel-%d.npz" % i])
                                      for i in range(3)], "candidate bank identity mismatch")
        item.update(weights=files["final.pt"], sealed=files["bank/sealed.json"])
    item.update(verified=True, receipts=sha(receipt))


def progress(run, item):
    score = item["arm"] == "score"
    data = read(run/"progress.json")
    default = "queued" if item["state"] == "PENDING" else "starting"
    expected = 0 if score else 10
    if not score:
        done = read(run/"done.json")
        item["train_step"] = done.get("step", data.get("step",0) if data.get("stage")=="train" else 0)
        points = done.get("points") or data.get("points")
        if points:
            last = points[-1]
            for k in ("loss", "endpoint_loss", "mixed", "gradient"):
                if k in last:
                    item[k] = last[k]
        bank = read(run/"bank"/"progress.json")
        if bank or done:
            data, default, expected = bank, "bank", 189
    stage = data.get("stage", default)
    step, total = data.get("step",0), data.get("total",expected)
    if item["state"] == "COMPLETED" and item["verified"]:
        stage = "complete"
        step = total = total or 1
    item.update(stage=stage, step=step, total=total, target=total,
                stage_seconds=data.get("seconds"), peak_bytes=data.get("peak_bytes"),
                eta_minutes=data.get("eta_minutes") if item["state"] == "RUNNING" else None,
                eta_scope=data.get("eta_scope","current stage"))


def snapshot():
    entries = [s.split() for s in (ROOT/"requests.txt").read_text().splitlines() if s.strip()]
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
        run = ROOT/"jobs"/job
        item = dict(id=job, tag=tag, version=tag, arm=arm, parent=parent, parents=parent,
                    limit=int(minutes), minutes=int(minutes), verified=False,
                    aggregate=None, receipts=None, code=None, state="UNKNOWN", seconds=0,
                    start=None, end=None, exit=None)
        try:
            if job in records:
                name,state,seconds,limit,start,end,exitcode = records[job]
                state = state.split()[0].strip("+")
                item.update(state=state, seconds=int(seconds), start=start, exit=exitcode,
                            end=None if state in ACTIVE else end)
                require(name == "ph-w1-"+arm and minutes == limit, "unexpected Slurm name or limit")
            item["code"] = sha(ROOT/"src"/tag/"hashes.txt")
            if (run/"code.txt").is_file():
                require(sha(run/"code.txt") == item["code"], "staged code differs from job")
            if item["state"] == "COMPLETED":
                require(item["exit"] == "0:0", "unexpected completion exit")
                verify(run,item)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            # One bad or not-yet-visible receipt must not hide other requests.
            item["error"] = str(exc)
        progress(run,item)
        items.append(item)
    return dict(checked=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                jobs=items)


if __name__ == "__main__":
    print(json.dumps(snapshot(), allow_nan=False))
