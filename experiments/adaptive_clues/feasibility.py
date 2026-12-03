"""Certificate-aware comparison of adaptive and precommitted clues on fresh Sudoku parents."""
import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
from math import log2
from pathlib import Path
import random
import subprocess

import numpy as np

from experiments.parallel_hypotheses_worlds.generate import canonical, digest, sha, valid
from experiments.parallel_hypotheses_worlds.independent_check import solve as exact_cover


SOURCE_SHA = "84b5260f11d03bd79177ccdc657160a768481dee42b5bf41853aafea687f8def"
WORLD_FILES = ("worlds-private","new-worlds-private","training-worlds-private",
               "ph6-private","ph6-training-private","orientation-private")


def select(args, *, salt="adaptive-four/originals/", excluded_originals=(), count=256):
    assert sha(args.source)==SOURCE_SHA
    matched=json.loads(args.membership.read_text())
    with np.load(args.training,allow_pickle=False) as train:
        old=set(train["ids"])
        forms={canonical(v.tolist()) for v in train["x"]}
        forms.update(canonical(v.tolist()) for v in train["y"]+1)
    blocked=old.union(matched["dev_ids"],matched["heldout_ids"])
    source=args.source.read_bytes()
    records={}
    for r in csv.DictReader(source[:source.rfind(b"\n")+1].decode().splitlines()):
        x=list(map(int,r["question"].replace(".","0")))
        uid=hashlib.sha256(bytes(x)).hexdigest()
        if uid not in blocked:
            records[uid]=(x,list(map(int,r["answer"])),r["source"])
    previous=sorted(records,key=lambda uid:digest("ph5-confirm/"+uid))[:1608]
    excluded=set(previous).union(matched["original_ids"])
    for name in WORLD_FILES:
        for row in json.loads((args.private/(name+".json")).read_text()):
            excluded.add(row["id"])
            forms.update(canonical(v) for v in [row["board"],*row.get("solutions",[row.get("solution")])])
    for current in args.exclude:
        with np.load(current,allow_pickle=False) as cohort:
            for name in ("train","cal","dev","ood"):
                if name+"_ids" not in cohort:
                    continue
                excluded.update(cohort[name+"_ids"].tolist())
                for k in ("x","y"):
                    forms.update(canonical(v.tolist()) for v in cohort[name+"_"+k]-1)
    excluded.update(excluded_originals)
    for uid in excluded_originals:
        if uid in records:
            x,y,_=records[uid]
            forms.update((canonical(x),canonical(y)))
    selected=[]
    for uid in sorted(set(records)-excluded,key=lambda u:digest(salt+u)):
        x,y,family=records[uid]
        keys={canonical(x),canonical(y)}
        if keys & forms:
            continue
        selected.append((uid,x,y,family))
        forms.update(keys)
        if len(selected)==count:
            break
    assert len(selected)==count
    return selected


def groups(worlds,cell):
    out={}
    for world in worlds:
        out.setdefault(world[cell],[]).append(world)
    return out


def entropy(worlds,cell):
    return -sum((len(group)/len(worlds))*log2(len(group)/len(worlds)) for group in groups(worlds,cell).values())


def plan(worlds,cells):
    fixed,pair=max((len({(world[i],world[j]) for world in worlds}),(i,j))
                   for i,j in itertools.combinations(cells,2))
    adaptive=0
    for first in cells:
        per_reply={}
        branches=groups(worlds,first)
        for value,branch in branches.items():
            per_reply[value]=max((len(groups(branch,j)),-j) for j in cells if j!=first)
        num=sum(count for count,_ in per_reply.values())
        if num>adaptive:
            adaptive=num
            optimal=(first,{a:-j for a,(_,j) in per_reply.items()})
    greedy_first=min(cells,key=lambda c:(-entropy(worlds,c),c))
    greedy=sum(len(groups(branch,min((j for j in cells if j!=greedy_first),key=lambda j:(-entropy(branch,j),j))))
               for branch in groups(worlds,greedy_first).values())
    first,second=optimal
    crossed=[]
    for observed,branch in groups(worlds,first).items():
        for donor,query in second.items():
            if donor==observed:
                continue
            correct=len(groups(branch,second[observed]))
            swapped=len(groups(branch,query))
            crossed.append((correct,swapped))
    return dict(fixed=fixed,adaptive=adaptive,greedy=greedy,first_question=first,second_questions=second,
                fixed_questions=pair,crossings=len(crossed),crossings_hurt=sum(a>b for a,b in crossed))


def main():
    parser=argparse.ArgumentParser()
    for key in ("source","solver","training","membership","private","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--exclude",type=Path,nargs="+",required=True)
    args=parser.parse_args()
    sample=select(args)
    rows=[]
    counts=Counter()
    with subprocess.Popen([args.solver,"5"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as solver:
        def solve(x,reverse=0):
            solver.stdin.write("".join(map(str,x))+f" {reverse} 300000\n")
            solver.stdin.flush()
            capped,nodes,n,*grids=solver.stdout.readline().split()
            sols=[list(map(int,g)) for g in grids]
            assert len(sols)==int(n) and all(valid(s,x) for s in sols)
            counts["enumerations"]+=1
            counts["nodes"]+=int(nodes)
            return capped=="1",sols
        for uid,x,y,family in sample:
            row=dict(id=uid,family=family)
            rows.append(row)
            capped,original=solve(x)
            if capped or original!=[y]:
                row["status"]="uncertified_original"
                continue
            row["status"]="no_four_completion_board"
            rng=random.Random(digest("adaptive-four/removals/"+uid))
            for attempt in range(4):
                board=x.copy()
                clues=[i for i,d in enumerate(x) if d]
                rng.shuffle(clues)
                for removed,i in enumerate(clues[:20],start=1):
                    board[i]=0
                    capped,worlds=solve(board)
                    if capped or len(worlds)>=5:
                        counts["capped_removal" if capped else "five_or_more"]+=1
                        break
                    if len(worlds)==4:
                        capped,reverse=solve(board,1)
                        if capped or sorted(worlds)!=sorted(reverse):
                            counts["failed_reverse_certification"]+=1
                            break
                        independent, nodes = exact_cover(board, max_solutions=5)
                        assert sorted(independent) == sorted(worlds)
                        counts["independent_certifications"] += 1
                        counts["independent_nodes"] += nodes
                        row.update(status="certified",attempt=attempt+1,removed=removed,
                                   **plan(worlds,[j for j,d in enumerate(board) if d==0]))
                        break
                if row["status"]=="certified":
                    break
        solver.stdin.close()
        assert solver.wait()==0
    certified=[r for r in rows if r["status"]=="certified"]
    gain=[r["adaptive"]-r["fixed"] for r in certified]
    mean=sum(gain)/(4*len(gain)) if gain else 0.
    wins=sum(g>0 for g in gain)
    sources = [args.training,args.membership,*args.exclude,
               *(args.private/(name+".json") for name in WORLD_FILES)]
    result=dict(source_sha=SOURCE_SHA,solver_sha=sha(args.solver),
                exclusion_sha256={path.name:sha(path) for path in sources},
                parents=len(rows),certified=len(gain),
                wins=wins,mean_gain=mean,gate=wins>=20 and mean>=.05,
                optimal_fixed=np.mean([r["fixed"]/4 for r in certified]) if gain else None,
                optimal_adaptive=np.mean([r["adaptive"]/4 for r in certified]) if gain else None,
                greedy=np.mean([r["greedy"]/4 for r in certified]) if gain else None,
                counts=dict(counts),rows=rows)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print({k:v for k,v in result.items() if k!="rows"})


if __name__=="__main__":
    main()
