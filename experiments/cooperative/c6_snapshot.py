"""Export aggregate C6 Slurm and fit records. Execute in the private job root."""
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
    entries = [r.split() for r in Path("src/requests.txt").read_text().splitlines()]
    columns = "JobIDRaw,JobName,State,ElapsedRaw,TimelimitRaw,Start,End,ExitCode"
    out = subprocess.check_output(["sacct","-X","-n","-P","-j",",".join(t[0] for t in entries),
                                   "-o",columns],universal_newlines=True)
    records = {row[0]:row[1:] for row in (line.split("|") for line in out.splitlines())}
    jobs = []
    for job,tag,arm,parents,bank,limit in entries:
        name,state,seconds,minutes,start,end,exit_code=records[job]
        assert name=="ph-c6-"+arm and minutes==limit
        state=state.split()[0].strip("+")
        run=Path("jobs")/job
        code=sha(Path("src")/tag/"hashes.txt")
        if (run/"code.txt").is_file():
            assert code==sha(run/"code.txt")
        item=dict(id=job,version=tag,arm=arm,parents=parents,bank=bank,code=code,
                  state=state,seconds=int(seconds),minutes=int(minutes),start=start,exit=exit_code,
                  end=None if state in ("PENDING","RUNNING","COMPLETING") else end)
        if tag.startswith("m"):
            p=read(run/"progress.json")
            item["progress"]={k:v for k,v in p.items() if k not in ("config","files")} if p else None
        if tag.startswith("t"):
            for k in ("trace","audit","config","progress"):
                item[k]=read(run/(k+".json"))
        if tag.startswith("v"):
            item["progress"]=read(run/"progress.json")
            if (run/"sealed.json").exists():
                item["seal"]=sha(run/"sealed.json")
        else:
            d=read(run/"done.json")
            if d:
                assert d["code"]==code and d["job"]==job
                item["done"]=d
                item["done_sha"]=sha(run/"done.json")
        if state=="COMPLETED":
            assert exit_code=="0:0" and (run/"receipts.sha256").exists()
            if tag.startswith("v"):
                assert item.get("seal")
            else:
                assert item.get("done")
            for line in (run/"receipts.sha256").read_text().splitlines():
                h,filename=line.split()
                if not filename.endswith((".npz",".pt")):
                    assert sha(run/filename)==h
        jobs.append(item)
    return dict(checked=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),jobs=jobs)


if __name__=="__main__":
    print(json.dumps(snapshot(), allow_nan=False))
