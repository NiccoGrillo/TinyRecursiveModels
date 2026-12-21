"""Recompute the Sudoku stress order with a scalar, set-based singles procedure."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess

from .cohort import HERE, OFFICIAL, POOL, SIZE, check, sha, digest, key, uid

ROWS = [list(range(9*r,9*r+9)) for r in range(9)]
COLS = [list(range(c,81,9)) for c in range(9)]
BOXES = [[i+d for d in (0,1,2,9,10,11,18,19,20)] for i in (0,3,6,27,30,33,54,57,60)]
UNITS = ROWS+COLS+BOXES
DIGITS = set(range(1,10))


def left(puzzle,solution):
    board=list(puzzle)
    empty={i for i in range(81) if not board[i]}
    while empty:
        legal={i:DIGITS.copy() for i in empty}
        for unit in UNITS:
            seen={board[i] for i in unit}
            for i in unit:
                if i in empty:
                    legal[i]-=seen
        forced={i:next(iter(d)) for i,d in legal.items() if len(d)==1}
        for unit in UNITS:
            positions={}
            for i in unit:
                for d in legal.get(i,()):
                    positions[d]=None if d in positions else i
            for d,cell in positions.items():
                if cell is not None:
                    forced[cell]=d
        if not forced:
            break
        for i,d in forced.items():
            check(solution[i]==d,"incorrect inferred digit")
            board[i]=d
        empty.difference_update(forced)
    return len(empty)


def audit(work, test, enumerator):
    frozen=json.loads((HERE/"evidence/cohort.json").read_text())
    check(sha(work/"boards")==frozen["candidates"] and sha(test)==OFFICIAL and
          sha(enumerator)==frozen["enumerator"],"incorrect sources")
    records=(work/"boards").read_text().splitlines()
    order=[]
    for base in (0,POOL):
        entries=[]
        for idx in range(base,base+POOL,512):
            part=records[idx:idx+512]
            request="".join(row.split()[0]+" 0 10000000\n" for row in part)
            replies=subprocess.run([str(enumerator),"2"],input=request,capture_output=True,
                                   text=True,check=True).stdout.splitlines()
            for row,answer in zip(part,replies,strict=True):
                x,y=row.split()
                capped,nodes,n,unique=answer.split()
                check(capped=="0" and n=="1" and y==unique,"nonunique")
                puzzle=bytes(map(int,x))
                check(puzzle.count(0)==57+base//POOL,"clues")
                entries.append((-left(puzzle,bytes(map(int,y))),-int(nodes),uid(puzzle)))
        order.extend(sorted((r[-1] for r in sorted(entries)[:SIZE]),key=lambda k:digest("robust-order/"+k)))
    check(digest("".join(order))==frozen["order"],"different sample or ordering")
    counters=[Counter() for _ in range(3)]
    with test.open(newline="") as stream:
        for record in csv.DictReader(stream):
            x=bytes(map(int,record["question"].replace(".","0")))
            y=bytes(map(int,record["answer"]))
            for count,pattern in zip(counters,(key(x),key(y),bytes(i!=0 for i in x)),strict=True):
                count[pattern]+=1
    check(all(sum(c.values())==422786 for c in counters),"public scan")
    public={name:dict(unique=len(c),max_group=max(c.values()),rows_in_repeats=sum(n for n in c.values() if n>1))
            for name,c in zip(("digit_canonical_question","digit_canonical_answer","clue_mask"),counters,strict=True)}
    return dict(order=frozen["order"],selected=len(order),certified=len(records),official=OFFICIAL,
                public=public,audit=sha(Path(__file__)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("work","test","enumerator"):
        parser.add_argument(name,type=Path)
    result=audit(**vars(parser.parse_args()))
    (HERE/"evidence/audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
