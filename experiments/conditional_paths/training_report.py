"""Audit final training records and paired schedules, without evaluating any solver."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .health import HERE, read, report as launch_report, check, sha
from .objective import COUNT_NAMES
from .schedule import STEPS, TRAIN, PACK, plan

ROOT = HERE/"evidence"
JOBS = {17: ("9666880","9666882"), 53: ("9666883","9666884")}
RECORDS = sorted({1,10,250,*range(100,STEPS+1,100)})
BLOCKS = [(0,1000), (1000,5000), (5000,10000), (10000,15000), (15000,STEPS)]
SIGNS = ("layouts","anchor_miss","all_untreated_miss","untreated_selected","decisions",
         "valid_alternative","natural_token_changes")


def replay(seed):
    schedule = hashlib.sha256()
    counts = np.zeros((3,4),int)
    draws = 0
    logs = {}
    seen = set()
    for s,k,t,ids in plan(seed):
        schedule.update(bytes((k,t))+ids.numpy().tobytes())
        if t==1:
            draws += len(ids)
            seen.update(ids.tolist())
        counts[k.bit_length()-2,t-1] += len(ids)
        if s in RECORDS:
            logs[s] = counts.copy(),draws,schedule.hexdigest()
            counts.fill(0)
    check(len(seen)==TRAIN,"incomplete exposure")
    return logs


def read_fit(path, seed, expected, final=True):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    steps = [v["step"] for v in rows]
    check(steps==(RECORDS if final else RECORDS[:len(rows)]),"missing training records")
    previous,time = 0,0.
    fields = ("grad","loss","gate_bce","decision","replacement","accept_probability","strength")
    for row in rows:
        t = row["step"]
        counts, draws, _ = expected[t]
        check(t-previous==row["updates"] and draws==row["draws"], "order or exposure")
        check(row["seconds"]>time and np.isfinite([row[x] for x in fields]).all() and row["grad"]>0,
              "loss or gradient")
        check((row["descents"],row["shadow_descents"],row["scores"])==(PACK*42*t,PACK*6*t,PACK*3*t//2),
              "work")
        m = np.asarray(row["strata"])
        check(m.shape==(3,4,len(COUNT_NAMES)) and m.min()>=0, "counter shape")
        f = {k:m[...,i] for i,k in enumerate(COUNT_NAMES)}
        check(np.array_equal(counts,f["layouts"]) and
              np.array_equal(counts*np.array([1,2,4])[:,None],f["decisions"]), "packing")
        check(np.array_equal(f["policy_selected"]-f["untreated_selected"], f["rescued"]-f["displaced"])
              and np.array_equal(f["policy_available"]-(counts-f["all_untreated_miss"]),
                                 f["added"]-f["lost"]), "counter drift")
        check((f["policy_selected"]<=f["policy_available"]).all() and
              (f["take"]<=f["decisions"]).all(), "impossible counts")
        check(("dev" in row)==(t==250 or t%5000==0), "development schedule")
        previous,time = t,row["seconds"]
    return rows


def tally(matrix):
    m = np.asarray(matrix)
    return dict(zip(COUNT_NAMES,m.reshape(-1,len(COUNT_NAMES)).sum(0).tolist(),strict=True))


def summarize(rows, last=STEPS):
    rows = [r for r in rows if r["step"]<=last]
    steps = np.array([r["step"] for r in rows])
    counts = np.array([r["strata"] for r in rows])
    windows = {}
    for start,stop in BLOCKS:
        used = (steps>start)&(steps<=stop)
        if not used.any():
            continue
        m = counts[used]
        windows[str(min(stop,last))] = dict(all=tally(m), by_segment=[tally(m[:,:,i]) for i in range(4)],
                                          last_eight_path=tally(m[:,2,3]))
    return dict(counts=tally(counts), windows=windows,
                by_width_segment={str(k):[tally(counts[:,i,j]) for j in range(4)]
                                  for i,k in enumerate((2,4,8))},
                development={str(v["step"]):v["dev"] for v in rows if "dev" in v},
                peak_bytes=max(v["peak_bytes"] for v in rows), elapsed=rows[-1]["seconds"],
                actual_solver_calls_excluding_dev=int(last*PACK*(42+6+6)))


def train_report(root=ROOT, snapshot=None):
    launch_report(root)
    final = snapshot is None
    logs,meta = {},{}
    for seed, jobs in JOBS.items():
        expected = replay(seed)
        for job in jobs:
            fit = root/"jobs"/job
            f = (fit if final else snapshot/job)/"train.jsonl"
            rows = read_fit(f,seed,expected,final)
            logs[job] = rows
            check(read(fit/"launch.json")["rows"]==rows[:6],"first records changed")
            cfg = read(fit/"config.json")
            meta[job] = dict(seed=seed,arm=cfg["arm"],log_sha=sha(f))
            if final:
                done = read(fit/"done.json")
                _,draws,digest = expected[STEPS]
                check((done["arm"],done["seed"],done["steps"],done["draws"],done["schedule_sha"])==
                      (cfg["arm"],seed,STEPS,draws,digest),"final fit identity")
                check(done["development"]==[[r["step"],r["dev"]] for r in rows if "dev" in r],
                      "inconsistent development")
                check(all(done[k]==rows[-1][k] for k in ("descents","scores","shadow_descents")),
                      "final work")
                check(len(bytes.fromhex(done["ema_sha"]))==32,"EMA digest")
                meta[job].update(ema_sha=done["ema_sha"],draws=draws,schedule=digest)
    size = min(len(x) for x in logs.values())
    last = RECORDS[size-1]
    for jobs in JOBS.values():
        u,v = [logs[j][:size] for j in jobs]
        signatures = []
        for rows in (u,v):
            m = np.asarray([r["strata"] for r in rows])
            signature = [m[:,:,:,COUNT_NAMES.index("anchor_miss")],
                         m[:,:,0,:][...,[COUNT_NAMES.index(n) for n in SIGNS]],
                         np.array([r["dev"]["native"] for r in rows if "dev" in r])]
            signatures.append(signature)
        check(all(np.array_equal(a,b) for a,b in zip(*signatures,strict=True)),
              "anchor or first-segment drift")
    return dict(through=last,notes=["Online training layout-segments can be correlated.",
                "After segment one an untreated continuation can inherit earlier edits.",
                "Scores and descents exclude development. Differentiable replay adds six packed steps per update."],
                jobs={j:dict(**meta[j],**summarize(rows,last)) for j,rows in logs.items()})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--snapshot",type=Path)
    args = p.parse_args()
    data = train_report(snapshot=args.snapshot)
    args.out.write_text(json.dumps(data,allow_nan=False,sort_keys=True,indent=2)+"\n")
    print("verified shared schedules and observed counters through",data["through"])
    for j,d in data["jobs"].items():
        print(j,d["arm"],d["seed"],[v["take"] for v in d["development"].values()])
