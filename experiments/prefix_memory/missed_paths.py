"""Descriptive decomposition of two archived ordinary runs, with no neural execution.

Pipe both private.npz files as a tar stream. Only aggregate counts leave this script.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np


def legal_chain(x,p):
    # Diagnostic only. PATH=5, S=3, G=4, EMPTY=2 in this pinned archive.
    if not ((x==p)|((x==2)&(p==5))).all():
        return False
    grid = np.pad(((p==5)|(x==3)|(x==4)).reshape(30,30),1)
    ends = np.pad(((x==3)|(x==4)).reshape(30,30),1)
    n = grid[:-2,1:-1].astype(int)+grid[2:,1:-1]+grid[1:-1,:-2]+grid[1:-1,2:]
    if not np.all(n[grid[1:-1,1:-1]] == (2-ends[1:-1,1:-1])[grid[1:-1,1:-1]]):
        return False
    where = [tuple(np.argwhere(ends)[0])]
    reached = set(where)
    while where:
        i,j = where.pop()
        for v in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
            if grid[v] and v not in reached:
                reached.add(v)
                where.append(v)
    return len(reached)==int(grid.sum())


def describe(q,y,pred,records):
    hit = records["main_strict"]
    ix = np.arange(len(q))
    pick = records["main_winner"][-1]
    sel = hit[-1,ix,pick]
    within = hit[-1].any(-1)
    successful = hit.any((0,2))
    lowest = records["main_energy"].transpose(1,0,2).reshape(len(q),-1).argmin(-1)
    retained = hit.transpose(1,0,2).reshape(len(q),-1)[ix,lowest]
    selections = {}
    for key,mask in (("overlooked",~sel & within),("earlier_only",~within & successful),
                     ("no_success",~successful)):
        counts = dict(cases=int(mask.sum()),legal_longer=0,broken=0,too_few=0,same_length=0,
                      too_many=0,all_identical=0,missing_reference_symbols=0)
        for i in np.flatnonzero(mask):
            cand = pred[-1,i,pick[i]]
            delta = int((cand==5).sum())-int((y[i]==5).sum())
            chain = legal_chain(q[i],cand)
            if chain:
                assert delta>0
                counts["legal_longer"] += 1
            else:
                counts["broken"] += 1
            counts["too_few" if delta<0 else "too_many" if delta>0 else "same_length"]+=1
            counts["all_identical"] += int(np.all(pred[-1,i]==cand))
            counts["missing_reference_symbols"] += int((pred[-1,i]!=y[i]).all(0).any())
        selections[key] = counts
    retained_failures = {}
    flattened = pred.transpose(1,0,2,3).reshape(len(q),-1,900)
    mixed = hit.any((0,2))&~hit.all((0,2))
    for k,mask in (("overlooked",successful&~retained),("no_success",~successful)):
        failures = np.flatnonzero(mask)
        longer = 0
        for i in failures:
            grid = flattened[i,lowest[i]]
            if legal_chain(q[i],grid):
                assert (grid==5).sum()>(y[i]==5).sum()
                longer += 1
        retained_failures[k] = dict(cases=len(failures),legal_longer=longer,broken=len(failures)-longer)
    return dict(n=len(q),selected=int(sel.sum()),available=int(within.sum()),mixed=int(mixed.sum()),
                archive_misses=retained_failures,
                available_at_any_read=int(successful.sum()),best_energy_all_reads=int(retained.sum()),
                archive_gain=int((retained & ~sel).sum()),archive_loss=int((~retained & sel).sum()),
                misses=selections)


def audit(test,root):
    testsha = hashlib.sha256(test.read_bytes()).hexdigest()
    with test.open() as f:
        rows = list(csv.DictReader(f))
    def field(name):
        table = bytes(("# SGo".find(chr(k))+1 for k in range(256)))
        return np.frombuffer(b"".join(row[name].encode() for row in rows).translate(table),np.uint8).reshape(len(rows),900)
    q,y = field("question"),field("answer")
    result = {}
    with tarfile.open(fileobj=sys.stdin.buffer,mode="r|*") as archive:
        for member in archive:
            j = member.name.split("/")[0]
            assert j in ("9653909","9656676") and member.name==j+"/private.npz" and j not in result
            body = archive.extractfile(member).read()
            folder = root/"jobs"/j
            meta = json.loads((folder/"predict.json").read_text())
            assert meta["test_sha"]==testsha and meta["grids_sha"]==hashlib.sha256(body).hexdigest()
            with np.load(io.BytesIO(body),allow_pickle=False) as raw, np.load(folder/"outcomes.npz") as records:
                result[j] = describe(q,y,raw["main"],records)
    assert len(result)==2
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("test",type=Path)
    args=p.parse_args()
    print(json.dumps(audit(args.test,Path(__file__).parent/"evidence"),indent=2,allow_nan=False))
