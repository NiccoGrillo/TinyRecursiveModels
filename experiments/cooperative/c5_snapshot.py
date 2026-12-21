"""Export aggregate C5 Slurm and fit records. Execute in the private job root."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import subprocess


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    if path.is_file():
        return json.loads(path.read_text())
    return None


def snapshot():
    entries=[r.split() for r in Path("src/requests.txt").read_text().splitlines()]
    older={"9787148":17,"9793902":53}
    ids=[t[0] for t in entries]+list(older)
    out=subprocess.check_output(["sacct","-X","-n","-P","-j",",".join(ids),
        "-o","JobIDRaw,JobName,State,ElapsedRaw,TimelimitRaw,Start,End,ExitCode"],universal_newlines=True)
    records={row[0]:row[1:] for row in (line.split("|") for line in out.splitlines())}
    def brief(job,title,limit):
        name,state,seconds,minutes,start,end,exit_code=records[job]
        assert name==title and minutes==str(limit)
        state=state.split()[0].strip("+")
        return dict(id=job,state=state,seconds=int(seconds),minutes=int(minutes),start=start,exit=exit_code,
                    end=None if state in ("PENDING","RUNNING","COMPLETING") else end)
    c3=[]
    for job,seed in older.items():
        obj=brief(job,"ph-c3-eval-"+str(seed),540)
        obj["seed"]=seed
        log=Path("../ph-cooperative-eval-eb29c90-v1/jobs")/(job+".log")
        if log.exists():
            for line in log.read_text().splitlines():
                if line.startswith("batches "):
                    parts=line.split()
                    obj["batches"]=int(parts[1])
                    obj["total"]=int(parts[3])
                    obj["rate_seconds"]=float(parts[5])/int(parts[1])
        c3.append(obj)
    jobs=[]
    for jid,tag,arm,parent,bank,limit in entries:
        run=Path("jobs")/jid
        code=sha(Path("src")/tag/"hashes.txt")
        if (run/"code.txt").is_file():
            assert sha(run/"code.txt")==code
        entry=dict(**brief(jid,"ph-c5-"+arm,limit),version=tag,arm=arm,prior=parent,
                   bank=bank,code=code)
        if arm.startswith("eval"):
            entry["progress"]=read(run/"progress.json")
            if (run/"sealed.json").exists():
                entry["seal"]=sha(run/"sealed.json")
        else:
            for field in ("config","audit","trace","done"):
                entry[field]=read(run/(field+".json"))
            d=entry["done"]
            if d:
                assert d["code"]==code and d["job"]==jid and d["seed"]==17
                if arm=="bank":
                    assert sha(run/"bank.pt")==d["sha256"]
                else:
                    assert sha(run/"final.pt")==d["sha256"]
                    assert all(sha(run/(k+".json"))==d[k] for k in ("audit","trace","config"))
                entry["done_sha"]=sha(run/"done.json")
        jobs.append(entry)
    return dict(checked=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),c3=c3,jobs=jobs)


if __name__=="__main__":
    print(json.dumps(snapshot(),allow_nan=False))
