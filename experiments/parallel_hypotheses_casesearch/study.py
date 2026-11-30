"""Root case splitting with a charged consensus write on original Sudoku boards."""
import argparse
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ALL = 511
DIGITS = tuple(1 << i for i in range(9))
UNITS = tuple(
    [tuple(9*r+c for c in range(9)) for r in range(9)] +
    [tuple(9*r+c for r in range(9)) for c in range(9)] +
    [tuple(9*(r+dr)+c+dc for dr in range(3) for dc in range(3))
     for r in (0,3,6) for c in (0,3,6)]
)
CAPS = (16, 64, 256)
ARMS = ("serial", "cached", "joint")
TRAIN_SHA = "71e6fc688d917ed7b72f7de8c9e01cde89de2793c5f2fb4c3ccb274eeb3126af"
COHORT_SHA = "2ac636f1f6834cc7eedc5ef7ee2f296add953ee188fee085fd154ac1c96874ac"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def candidates(puzzle):
    return [int(1 << (int(digit)-1)) if digit else ALL for digit in puzzle]


def solved(state):
    return (all(mask.bit_count() == 1 for mask in state) and
            all({state[i] for i in unit} == set(DIGITS) for unit in UNITS))


def pivot(state):
    return min((mask.bit_count(), i) for i, mask in enumerate(state) if mask.bit_count() > 1)[1]


class Exhausted(Exception):
    pass


@dataclass
class Trace:
    cap: int
    sweeps: int = 0
    root_closed: bool = False
    root_solved: bool = False
    root_pivot: int = -1
    root_worlds: int = 0
    surviving_worlds: int = 0
    viable_incomplete_worlds: int = 0
    joined: bool = False
    consensus_deletions: int = 0
    parent_following_deletions: int = 0
    next_pivot: int = -1
    cutoff: bool = False


def sweep(state, trace):
    if trace.sweeps == trace.cap:
        raise Exhausted()
    trace.sweeps += 1
    for unit in UNITS:
        singles = 0
        for i in unit:
            mask = state[i]
            if mask in DIGITS:
                if singles & mask:
                    return False
                singles |= mask
        unique = repeated = 0
        for i in unit:
            mask = state[i]
            if mask not in DIGITS:
                mask &= ~singles
                if not mask:
                    return False
                state[i] = mask
            repeated |= unique & mask
            unique |= mask
        if unique != ALL:
            return False
        hidden = ALL ^ repeated
        for i in unit:
            required = state[i] & hidden
            if required:
                if required not in DIGITS:
                    return False
                state[i] = required
    return True


def close(state, trace):
    while True:
        previous = state.copy()
        if not sweep(state, trace):
            return False
        if state == previous or solved(state):
            return True


def dfs(state, trace, closed=False):
    if not closed and not close(state, trace):
        return None
    if solved(state):
        return state
    if all(mask in DIGITS for mask in state):
        return None
    cell = pivot(state)
    for digit in DIGITS:
        if state[cell] & digit:
            child = state.copy()
            child[cell] = digit
            result = dfs(child, trace)
            if result is not None:
                return result
    return None


def join(children):
    merged = children[0].copy()
    for child in children[1:]:
        for i, mask in enumerate(child):
            merged[i] |= mask
    return merged


def deletions(before, after):
    return sum((a & ~b).bit_count() for a, b in zip(before, after))


def search(board, arm, trace):
    root = candidates(board)
    if not close(root, trace):
        return None
    trace.root_closed = True
    if solved(root):
        trace.root_solved = True
        return root
    trace.root_pivot = cell = pivot(root)
    trace.root_worlds = root[cell].bit_count()
    if arm == "serial":
        return dfs(root, trace, closed=True)
    children = []
    for digit in DIGITS:
        if root[cell] & digit:
            child = root.copy()
            child[cell] = digit
            if sweep(child, trace):
                children.append(child)
    trace.surviving_worlds = len(children)
    complete = [child for child in children if solved(child)]
    trace.viable_incomplete_worlds = len(children) - len(complete)
    if complete:
        return complete[0]
    if arm == "joint" and len(children) >= 2:
        merged = join(children)
        trace.consensus_deletions = deletions(root, merged)
        if trace.consensus_deletions:
            trace.joined = True
            before = merged.copy()
            if not sweep(merged, trace):
                return None
            trace.parent_following_deletions = deletions(before, merged)
            if merged != before and not solved(merged) and not close(merged, trace):
                return None
            if not solved(merged):
                trace.next_pivot = pivot(merged)
            return dfs(merged, trace, closed=True)
    for child in children:
        result = dfs(child, trace)
        if result is not None:
            return result
    return None


def solve(board, arm, cap):
    trace = Trace(cap)
    start = time.perf_counter_ns()
    try:
        found = search(board, arm, trace)
    except Exhausted:
        found = None
        trace.cutoff = True
    elapsed_us = (time.perf_counter_ns()-start)/1000
    answer = None
    if found is not None:
        assert solved(found)
        answer = [mask.bit_length() for mask in found]
        assert all(not given or int(given) == val for given, val in zip(board, answer))
    return answer, dict(**asdict(trace), elapsed_us=elapsed_us)


def load(source, membership, previous):
    prior = json.loads(previous.read_text())
    cohort = json.loads(membership.read_text())
    assert sha(membership.read_bytes()) == COHORT_SHA
    assert sha((source/"dataset.json").read_bytes()) == cohort["source_manifest"]
    assert sha((source/"train.npz").read_bytes()) == TRAIN_SHA
    with np.load(source/"train.npz", allow_pickle=False) as archive:
        ids = archive["ids"].tolist()
        assert len(ids) == len(set(ids)) == 8192
        excluded = set().union(*(cohort[k] for k in ("original_ids","dev_ids","heldout_ids")))
        prior_ids = [r["id"] for r in prior["rows"]]
        eligible = sorted(set(ids)-excluded, key=lambda i: sha(("ph3-v1/"+i).encode()))
        assert eligible[:256] == prior_ids
        eligible = set(eligible) - set(prior_ids)
        chosen = sorted(eligible, key=lambda i: sha(("ph4-casesearch-v1/"+i).encode()))[:256]
        index = {task:i for i, task in enumerate(ids)}
        rows = [index[i] for i in chosen]
        return chosen, archive["x"][rows], archive["y"][rows]+1, len(eligible)


def report(rows):
    output = {}
    for cap in CAPS:
        part = {}
        for arm in ARMS:
            arm_rows = [r["arms"][str(cap)][arm] for r in rows]
            part[arm] = dict(exact=sum(r["exact"] for r in arm_rows),
                             cutoff=sum(r["cutoff"] for r in arm_rows),
                             root_solved=sum(r["root_solved"] for r in arm_rows),
                             root_unclosed=sum(not r["root_closed"] for r in arm_rows),
                             reached_join=sum(r["joined"] for r in arm_rows),
                             following_deletion=sum(r["parent_following_deletions"]>0 for r in arm_rows),
                             changed_next_pivot=sum(r["next_pivot"]>=0 and r["next_pivot"]!=r["root_pivot"] for r in arm_rows),
                             median_sweeps=float(np.median([r["sweeps"] for r in arm_rows])),
                             total_sweeps=sum(r["sweeps"] for r in arm_rows),
                             wall_seconds=sum(r["elapsed_us"] for r in arm_rows)*1e-6,
                             sweep_q10_q90=np.quantile([r["sweeps"] for r in arm_rows],[.1,.9]).tolist(),
                             median_us=float(np.median([r["elapsed_us"] for r in arm_rows])))
        for other in ("cached", "serial"):
            diffs = [int(r["arms"][str(cap)]["joint"]["exact"])-int(r["arms"][str(cap)][other]["exact"]) for r in rows]
            bs = np.random.default_rng(417).choice(diffs,(2000,len(diffs))).mean(1)
            part["joint_minus_"+other]=dict(gains=diffs.count(1),losses=diffs.count(-1),
                                            delta=float(np.mean(diffs)), paired_percentile95=np.quantile(bs,[.025,.975]).tolist())
        eligible = [r for r in rows if r["arms"][str(cap)]["joint"]["parent_following_deletions"]>0]
        part["signature_wins_both"] = [r["id"] for r in eligible if r["arms"][str(cap)]["joint"]["exact"] and
                                       all(not r["arms"][str(cap)][a]["exact"] for a in ("serial", "cached"))]
        output[str(cap)] = part
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--cohort",type=Path,required=True)
    p.add_argument("--prior",type=Path,default=HERE.parent/"parallel_hypotheses_sudoku"/"intervention-gh200.json")
    p.add_argument("--out",type=Path,default=HERE/"results")
    args=p.parse_args()
    ids,x,labels,eligible=load(args.source,args.cohort,args.prior)
    rows=[]
    for i,(key, board) in enumerate(zip(ids,x)):
        arms={}
        for cap in CAPS:
            predictions={}
            details={}
            for arm in ARMS:
                predictions[arm], details[arm] = solve(board,arm,cap)
            for arm,pred in predictions.items():
                details[arm]["exact"]=pred==labels[i].tolist()
                details[arm]["answer_sha256"]=sha(bytes(pred)) if pred is not None else None
            arms[str(cap)]=details
        rows.append(dict(id=key, clues=int(np.count_nonzero(board)), arms=arms))
    summary=dict(protocol_sha256=sha((HERE/"PROTOCOL.md").read_bytes()), source_sha256=sha(Path(__file__).read_bytes()),
                 train_file_sha256=TRAIN_SHA, cohort_sha256=COHORT_SHA, prior_sha256=sha(args.prior.read_bytes()),
                 split_sha256=sha("\n".join(ids).encode()), eligible=eligible, n=len(ids), python=sys.version,
                 platform=platform.platform(), numpy=np.__version__, gpu_hours=0, batch=1,
                 arms=report(rows))
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"boards.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({c:{a:s[a]["exact"] for a in ARMS} for c,s in summary["arms"].items()}))


if __name__ == "__main__":
    main()
