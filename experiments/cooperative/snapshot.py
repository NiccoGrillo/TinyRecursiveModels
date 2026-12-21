"""Read the C3 submission ledger, Slurm accounting and allowlisted scalar logs."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess


def summarize(run, arm, seed):
    if not (run/"config.json").is_file():
        return dict(seed=seed,ready=False,steps=0,final=None,points=[])
    def read(name):
        return json.loads((run/name).read_text())
    c = read("config.json")
    assert c["arm"]==arm and c["seed"]==seed and c["steps"]==6000
    ready = (run/"audit.json").is_file()
    if ready:
        a = read("audit.json")
        assert a["replay"] and a["native"] and min(a["terminal_grads"].values())>0
    trace = read("trace.json") if (run/"trace.json").is_file() else []
    points = []
    for p in trace:
        keys = ("step","updates","seconds","unique","max_reuse","peak_bytes")
        points.append(dict(**{k:p[k] for k in keys},loss=p["mean"]["loss"],
                           nll=p["mean"]["nll"],counts=p["counts"],dev=p.get("dev")))
    last = trace[-1]["step"] if trace else 0
    final = None
    if (run/"done.json").is_file():
        receipt = read("done.json")
        assert receipt["arm"]==arm and receipt["seed"]==seed and receipt["step"]==last==6000
        final = receipt["sha256"]
    return dict(seed=seed,ready=ready,steps=last,final=final,points=points)


def snapshot():
    entries = [r.split() for r in Path("src/requests.txt").read_text().splitlines()]
    columns = "JobIDRaw,JobName,State,ElapsedRaw,TimelimitRaw,Start,End,ExitCode"
    out = subprocess.check_output(["sacct","-X","-n","-P","-j",",".join(t[0] for t in entries),
                                   "-o",columns],universal_newlines=True)
    records = {row[0]:row[1:] for row in (line.split("|") for line in out.splitlines())}
    jobs = []
    for jid,tag,arm,first,prior in entries:
        name,state,seconds,minutes,start,end,exit_code = records[jid]
        assert name=="ph-c3-"+arm and int(minutes)==540
        state = state.split()[0].strip("+")
        jobs.append(dict(id=jid,version=tag,arm=arm,first=int(first),prior=prior,
                         state=state,seconds=int(seconds),minutes=int(minutes),start=start,exit=exit_code,
                         end=None if state in ("PENDING","RUNNING","COMPLETING") else end,
                         fits=[summarize(Path("jobs")/str(seed)/jid,arm,seed)
                               for seed in (17,53) if seed>=int(first)]))
    return dict(checked=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),jobs=jobs)


if __name__=="__main__":
    print(json.dumps(snapshot(),allow_nan=False))
