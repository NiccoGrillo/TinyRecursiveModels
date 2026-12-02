"""Propose single edits using only existing ASTs and observed demonstrations."""
from copy import deepcopy
from itertools import zip_longest
import json

import numpy as np

ACTIONS = ("move","turnLeft","turnRight","pickMarker","putMarker")
PREDICATES = ("markersPresent","noMarkersPresent","leftIsClear","rightIsClear","frontIsClear")
BLOCKS = ("body","ifBody","elseBody")


def variants(program):
    def emit(path, index, edits):
        changed = deepcopy(program)
        block = changed
        for key in path:
            block = block[key]
        block[index:index+1] = edits
        return changed

    def walk(block, path):
        for i,node in enumerate(block):
            kind = node["type"]
            if kind in ACTIONS:
                for action in ACTIONS:
                    action_node = {"type":action}
                    if action != kind:
                        yield emit(path,i,[action_node])
                    yield emit(path,i,[action_node,node])
                    yield emit(path,i,[node,action_node])
                if len(block)>1:
                    yield emit(path,i,[])
                for count in (2,3):
                    yield emit(path,i,[{"type":"repeat","times":count,"body":[node]}])
            if kind=="repeat":
                for count in (node["times"]-1,node["times"]+1):
                    if 1<=count<=19:
                        yield emit(path,i,[dict(node,times=count)])
            if "condition" in node:
                for pred in PREDICATES:
                    if node["condition"]!={"type":pred}:
                        yield emit(path,i,[dict(node,condition={"type":pred})])
            for key in BLOCKS:
                if key in node:
                    yield from walk(node[key],[*path,i,key])
    yield from walk(program["run"],["run"])


def encoded(program):
    return json.dumps(program,sort_keys=True,separators=(",",":"))


def mismatch(predicted, gold):
    if len(predicted)==1:
        return 10_000
    r,c,d = predicted[2]
    ref_r,ref_c,ref_d = gold[2]
    markers = np.frombuffer(predicted[-1],np.uint16)
    ref_markers = np.frombuffer(gold[-1],np.uint16)
    return abs(r-ref_r)+abs(c-ref_c)+int(d!=ref_d)+np.count_nonzero(markers!=ref_markers)


def edited_candidates(bank, data, verdicts):
    """Return edits in fixed order, with no access to the target AST."""
    unique = set(map(encoded,bank))
    ranked = sorted(range(len(bank)),key=lambda i:(-verdicts[i],data[i]))
    budget = 1024
    streams = [variants(bank[i]) for i in ranked[:16]]
    for edits in zip_longest(*streams):
        for program in edits:
            if program is None:
                continue
            key = encoded(program)
            if key in unique:
                continue
            unique.add(key)
            yield program
            budget -= 1
            if budget==0:
                return
