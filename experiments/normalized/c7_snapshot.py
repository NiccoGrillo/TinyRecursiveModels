"""Run in the Isambard standardized root. Only small job receipts leave it."""
from pathlib import Path
import datetime
import hashlib
import json
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def snapshot():
    entries=[s.split() for s in Path("c7/requests.txt").read_text().splitlines()]
    columns="JobIDRaw,JobName,State,ElapsedRaw,TimelimitRaw,Start,End,ExitCode"
    out=subprocess.check_output(["sacct","-X","-n","-P","-j",",".join(s[0] for s in entries),"-o",columns],
                                universal_newlines=True)
    records={r[0]:r[1:] for r in (s.split("|") for s in out.splitlines())}
    items=[]
    for job,tag,arm,parent,minutes in entries:
        name,state,seconds,limit,start,end,exitcode=records[job]
        state=state.split()[0].strip("+")
        assert name=="ph-c7-"+arm and minutes==limit
        base=Path("mix" if arm=="mix" else "c7eval" if arm=="evaluation" else "c7")
        run=base/"jobs"/job
        code=sha(base/"src"/tag/"hashes.txt")
        if (run/"code.txt").is_file():
            assert sha(run/"code.txt")==code
        data=read(run/"progress.json")
        if arm.startswith("fold"):
            done=read(run/"status.json")
            step=done.get("step") if done.get("completed") else data.get("step",0)
            target=50000
        elif arm=="roles":
            done=read(run/"done.json")
            step=done.get("step",data.get("step",0))
            target=2400
        else:
            done={}
            target=3
            step=target if state=="COMPLETED" else len(data.get("fits",[]))
        item=dict(id=job,arm=arm,version=tag,parents=parent,minutes=int(limit),state=state,
                  seconds=int(seconds),start=start,code=code,exit=exitcode,step=step,target=target,
                  end=end if state not in ("PENDING","RUNNING","COMPLETING") else None,
                  eta_minutes=data.get("eta_minutes") if state=="RUNNING" else None)
        if state=="COMPLETED":
            assert exitcode=="0:0" and (run/"receipts.sha256").exists()
            schema={n:h for h,n in (s.split() for s in (run/"receipts.sha256").read_text().splitlines())}
            for n,h in schema.items():
                if n.endswith((".txt",".json")):
                    assert sha(run/n)==h
            item["receipts"]=sha(run/"receipts.sha256")
            item["verified"]=bool(done.get("completed") if arm.startswith("fold") else
                                  done.get("step")==target if arm=="roles" else "aggregate.json" in schema)
            if "aggregate.json" in schema:
                item["aggregate"]=schema["aggregate.json"]
            if done.get("solver_sha"):
                item["weights"]=done["solver_sha"]
        if arm.startswith("fold") and data:
            item["loss"]=data["loss"]
        items.append(item)
    return dict(checked=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                jobs=items)


if __name__=="__main__":
    print(json.dumps(snapshot(),allow_nan=False))
