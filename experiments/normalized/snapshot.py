"""Run on the login node from the study's solver directory, once per notebook refresh.

Read Slurm accounting and allowlisted scalar progress only. Never copy puzzle,
checkpoint, candidate or optimizer payloads into the publication tree.
"""
import json
from pathlib import Path
import subprocess
from datetime import datetime, timezone

def progress(path, seed):
    if not path.is_file():
        return []
    points = {}
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("progress ") and line.endswith("}"):
            d = json.loads(line[len("progress "):])
            assert d["seed"] == seed and d["total_steps"] == 50000
            points[d["step"]] = [d["step"], round(d["fit_seconds"], 3),
                                  round(d["loss"], 7), int(d["peak_bytes"])]
    return list(points.values())


def capture():
    requested = [s.split() for s in Path("src/requests.txt").read_text().splitlines()]
    columns = "JobIDRaw,JobName,State,ElapsedRaw,TimelimitRaw,Start,End,ExitCode"
    following = []
    for mode in ("evaluate","reader"):
        ledger = Path("..")/mode/"src/requests.txt"
        if ledger.exists():
            for line in ledger.read_text().splitlines():
                following.append([line.split()[0],mode,*line.split()[1:]])
    out = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", ",".join(r[0] for r in requested+following),
                                  "-o", columns], universal_newlines=True)
    records = {row[0]:row[1:] for row in (line.split("|") for line in out.splitlines())}
    jobs = []
    for jid, version, seed, prior, limit in requested:
        name, state, elapsed, minutes, start, end, code = records[jid]
        assert name == "ph-ebr50-"+seed and int(limit) == int(minutes)
        folder = Path("jobs") / jid
        status = json.loads((folder/"status.json").read_text()) if (folder/"status.json").exists() else {}
        points = progress(folder.with_suffix(".log"), int(seed))
        finished = bool(status.get("completed")) and (folder/"receipts.sha256").exists()
        state = state.split()[0].strip("+")
        jobs.append(dict(id=jid, seed=int(seed), version=version, prior=None if prior=="none" else prior,
                         state=state, seconds=int(elapsed), minutes=int(minutes), start=start,
                         end=None if state in ("PENDING", "RUNNING", "COMPLETING") else end,
                         exit=code, steps=points[-1][0] if points else 0, points=points,
                         saved=sorted(map(int,status.get("checkpoints",{}))),
                         final=status.get("solver_sha") if finished else None))
    downstream = []
    for jid, mode, version, parents, limit in following:
        name, state, elapsed, minutes, start, end, code = records[jid]
        assert name == "ph-maze-"+mode and int(minutes) == int(limit)
        downstream.append(dict(id=jid, mode=mode, version=version, parents=parents.split(":"),
                               state=state.split()[0].strip("+"), seconds=int(elapsed), minutes=int(minutes)))
    return dict(checked=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                columns=["step","fit_seconds","loss","peak_bytes"], jobs=jobs, downstream=downstream)


if __name__ == "__main__":
    print(json.dumps(capture(), allow_nan=False))
