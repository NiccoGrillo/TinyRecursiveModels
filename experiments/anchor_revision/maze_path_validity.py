"""Post-hoc shortest-route validity check for the 60 registered Maze-Hard endpoints."""
import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np


def neighbors(cell):
    i,j=cell
    return ((i-1,j),(i+1,j),(i,j-1),(i,j+1))


def shortest(layout):
    start=tuple(np.argwhere(layout==3)[0])
    goal=tuple(np.argwhere(layout==4)[0])
    passages={tuple(pos) for pos in np.argwhere(layout!=1)}
    distances,counts={start:0},{start:1}
    queue=deque([start])
    while queue:
        pos=queue.popleft()
        for node in neighbors(pos):
            if node not in passages:
                continue
            distance=distances[pos]+1
            if node not in distances:
                distances[node]=distance
                counts[node]=counts[pos]
                queue.append(node)
            elif distances[node]==distance:
                counts[node]+=counts[pos]
    return distances[goal],counts[goal],start,goal


def valid_solution(layout, candidate, length, start, goal):
    opened=layout==2
    if not np.array_equal(layout[~opened],candidate[~opened]) or not np.isin(candidate[opened],[2,5]).all():
        return False
    route={tuple(pos) for pos in np.argwhere(candidate==5)} | {start,goal}
    if len(route)!=length+1:
        return False
    reached={start}
    stack=[start]
    while stack:
        pos=stack.pop()
        adjacent=[n for n in neighbors(pos) if n in route]
        if len(adjacent)!=(1 if pos in (start,goal) else 2):
            return False
        for node in adjacent:
            if node not in reached:
                reached.add(node)
                stack.append(node)
    return reached==route


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    rows=[]
    for i in range(4,64):
        with np.load(args.traces/f"row-{i}.npz") as data:
            layout,ref=(data[key].reshape(30,30) for key in ("x","y"))
            final=data["logits"][-1].argmax(-1).reshape(30,30)
            length,multiplicity,start,goal=shortest(layout)
            assert valid_solution(layout,ref,length,start,goal)
            rows.append(dict(id=i,shortest_edges=length,shortest_routes=multiplicity,
                             exact=bool((final==ref).all()),valid=valid_solution(layout,final,length,start,goal)))
    args.output.write_text(json.dumps(dict(post_hoc=True,rows=rows),indent=2)+"\n")


if __name__=="__main__":
    main()
