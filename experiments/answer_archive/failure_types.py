"""Post-selection diagnostics. No inference-time reader imports route rules."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

from ..conditional_paths import report as trials
from ..prefix_memory.missed_paths import legal_chain
from .audit_records import training,load_choices,VALID
from .choices import READERS,PARTS,SEEDS,panel


def describe(s,off,x,y,grids,flags,choices):
    methods = ["archive",*READERS]
    results = {}
    ix = np.arange(len(x))
    guesses = {m:choices[m][s,off:off+len(x)] for m in methods}
    valid = {m:flags[ix,ids] for m,ids in guesses.items()}
    for m in methods:
        selected = valid[m]
        groups = dict(missed_available=~selected&flags.any(1),unavailable=~flags.any(1))
        if m!="archive":
            groups["rescued_from_archive"] = selected&~valid["archive"]
            groups["lost_from_archive"] = ~selected&valid["archive"]
        counts = {}
        for label,mask in groups.items():
            src = "archive" if label=="rescued_from_archive" else m
            record = dict(cases=int(mask.sum()),broken=0,longer=0,first_broken=None,first_longer=None)
            for i in np.flatnonzero(mask):
                grid = grids[i,guesses[src][i]]
                if legal_chain(x[i],grid):
                    if (grid==5).sum()<=(y[i]==5).sum():
                        raise ValueError("unexpected valid route in errors")
                    kind = "longer"
                else:
                    kind = "broken"
                record[kind]+=1
                if record["first_"+kind] is None:
                    record["first_"+kind] = dict(layout=off+int(i),
                        indices={method:int(a[i]) for method,a in guesses.items()},
                        correct={method:bool(a[i]) for method,a in valid.items()})
            counts[label] = record
        results[m] = counts
    return results


def read_private(test):
    choices,panels,info = load_choices(training())
    if trials.sha(test)!=trials.read(VALID)["test"]["sha256"]:
        raise ValueError("wrong layouts")
    with test.open() as f:
        rows = list(csv.DictReader(f))
    def field(name):
        table = bytes(("# SGo".find(chr(k))+1 for k in range(256)))
        return np.frombuffer(b"".join(row[name].encode() for row in rows).translate(table),np.uint8).reshape(len(rows),900)
    q,y = field("question"),field("answer")
    index,_ = trials.ledger(trials.EVIDENCE,False)
    pending = {f"{index[p,s][0]}/private_{s}.npz":(p,s) for p in PARTS for s in SEEDS}
    records = {}
    with tarfile.open(fileobj=sys.stdin.buffer,mode="r|*") as archive:
        for member in archive:
            part,seed = pending.pop(member.name)
            job = index[part,seed][0]
            meta = trials.read(trials.EVIDENCE/"jobs"/job/"predict.json")["runs"][str(seed)]
            body = archive.extractfile(member).read()
            if hashlib.sha256(body).hexdigest()!=meta["private_sha"]:
                raise ValueError("changed candidates")
            with np.load(io.BytesIO(body),allow_pickle=False) as raw:
                grids = panel(raw["grids"])
            off = 8192*PARTS.index(part)
            sl = slice(off,off+8192)
            records[f"{seed}_{part}"] = describe(SEEDS.index(seed),off,q[sl],y[sl],grids,
                panel(panels[seed,part]["strict"]),choices)
            del grids
    if pending:
        raise ValueError("missing partitions")
    totals = {}
    for method,groups in next(iter(records.values())).items():
        totals[method] = {label:{k:sum(r[method][label][k] for r in records.values())
                                  for k in ("cases","broken","longer")} for label in groups}
    return dict(job=info["job"],totals=totals,by_partition=records,
                note="Offline only. For gains inspect the failed energy choice. For harms inspect the learned choice.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("test",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    data = read_private(args.test)
    args.out.write_text(json.dumps(data,allow_nan=False,indent=2,sort_keys=True)+"\n")
    print(json.dumps(data["totals"]))
