"""Export aggregate C4 measurements only. Execute from the private C4 root."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import subprocess


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def summary(folder,tag):
    def optional(file):
        f = folder/(file+".json")
        return json.loads(f.read_text()) if f.is_file() else None
    target = Path("src")/tag/"hashes.txt"
    code = sha(target)
    result = dict(code=code)
    if (folder/"code.txt").is_file():
        assert sha(folder/"code.txt")==code
    config = optional("config")
    if config:
        assert config["seed"]==17 and config["writer_steps"]==3200
        result.update(layouts=config["layouts"],parameters=config["writer_parameters"])
    for f in ("audit","trace","probe","collection","signal","progress","learning"):
        result[f] = optional(f)
    result["done"] = optional("done")
    if result["done"]:
        d = result["done"]
        assert d["code"]==code and d["job"]==folder.name
        for key in ("audit","probe","config","writer","router"):
            suffix = ".pt" if key in ("writer","router") else ".json"
            assert sha(folder/(key+suffix))==d[key]
        for name,value in d["stages"].items():
            assert sha(folder/(name+".pt"))==value["sha256"]
    return result


def snapshot():
    entries = [r.split() for r in Path("src/requests.txt").read_text().splitlines()]
    out = subprocess.check_output(["sacct","-X","-n","-P","-j",",".join(t[0] for t in entries),
                  "-o","JobIDRaw,JobName,State,ElapsedRaw,TimelimitRaw,Start,End,ExitCode"],
                  universal_newlines=True)
    records = {row[0]:row[1:] for row in (line.split("|") for line in out.splitlines())}
    jobs = []
    for job,tag,seed,parent,limit in entries:
        name,state,seconds,minutes,start,end,exit_code = records[job]
        assert name=="ph-c4-17" and minutes==limit=="240" and seed=="17"
        state = state.split()[0].strip("+")
        jobs.append(dict(id=job,version=tag,prior=parent,state=state,seed=17,seconds=int(seconds),
                         minutes=int(minutes),start=start,exit=exit_code,
                         end=None if state in ("PENDING","RUNNING","COMPLETING") else end,
                         **summary(Path("jobs")/job,tag)))
    return dict(checked=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),jobs=jobs)


if __name__=="__main__":
    print(json.dumps(snapshot(),allow_nan=False))
