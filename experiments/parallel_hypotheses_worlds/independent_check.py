"""An independent exact-cover implementation checks each two-world certificate."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

# Each cell-digit assignment covers a cell and one digit in each of three units.
COVERS = []
for r in range(9):
    for c in range(9):
        for d in range(9):
            COVERS.append((9*r+c,81+9*r+d,162+9*c+d,243+9*(3*(r//3)+c//3)+d))

def solve(grid, max_solutions=3):
    columns={c:set() for c in range(324)}
    for i,groups in enumerate(COVERS):
        if grid[i//9] in (0,i%9+1):
            for col in groups: columns[col].add(i)
    results=[]; assignments=[]; nodes=0
    def visit():
        nonlocal nodes
        nodes+=1
        if not columns:
            out=[0]*81
            for a in assignments:out[a//9]=a%9+1
            results.append(out);return
        col=min(columns,key=lambda v:(len(columns[v]),v))
        for a in sorted(columns[col]):
            removed=[]
            for k in COVERS[a]:
                rows=columns.pop(k)
                removed.append((k,rows))
                for b in rows:
                    for other in COVERS[b]:
                        if other in columns: columns[other].remove(b)
            assignments.append(a);visit();assignments.pop()
            for k,rows in reversed(removed):
                for b in rows:
                    for other in COVERS[b]:
                        if other in columns:columns[other].add(b)
                columns[k]=rows
            if len(results)==max_solutions:break
    visit()
    return results,nodes

def main():
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args(); report=[]
    for r in json.loads(args.data.read_text()):
        cases=[r["board"]]
        for s in r["solutions"]:
            b=r["board"].copy();b[r["pivot"]]=s[r["pivot"]];cases.append(b)
        timings=[];counts=[]
        for j,b in enumerate(cases):
            t=time.perf_counter_ns(); sols,n=solve(b);timings.append((time.perf_counter_ns()-t)/1e6)
            assert sorted(sols)==sorted(r["solutions"] if j==0 else [r["solutions"][j-1]])
            counts.append(n)
        report.append(dict(id=r["id"],nodes=counts,ms=timings))
    args.output.write_text(json.dumps(dict(pairs_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),platform=platform.platform(),rows=report),separators=(',',':'))+'\n')
if __name__=="__main__":main()
