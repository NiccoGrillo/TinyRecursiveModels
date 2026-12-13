"""Audit shortest-path validity and natural returns on the 60 archived Maze-Hard runs."""
import argparse
from collections import deque
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "anchor_revision"))
from maze_path_validity import neighbors, shortest, valid_solution


def layers(layout, source):
    distance, count = {source: 0}, {source: 1}
    passages = {tuple(p) for p in np.argwhere(layout != 1)}
    queue = deque([source])
    while queue:
        v = queue.popleft()
        for w in neighbors(v):
            if w not in passages:
                continue
            if w not in distance:
                distance[w] = distance[v] + 1
                count[w] = 0
                queue.append(w)
            if distance[w] == distance[v] + 1:
                count[w] += count[v]
    return distance, count


def forced_membership(layout, start, goal, length, total_paths):
    left, before = layers(layout, start)
    right, after = layers(layout, goal)
    required = np.zeros_like(layout)
    for i, j in np.argwhere(layout == 2):
        v = (i, j)
        if left.get(v, np.inf) + right.get(v, np.inf) != length:
            required[v] = 2
        elif before[v] * after[v] == total_paths:
            required[v] = 5
    return required.flatten()


def episode(bits, switches):
    """First and first sustained successful observation, with no extrapolation."""
    first = np.flatnonzero(bits)
    failure = np.flatnonzero(~bits)
    enter = int(failure[-1] + 1) if len(failure) else 0
    sustained = enter < len(bits)
    return dict(first=int(first[0]) + 1 if len(first) else None,
                sustained=enter + 1 if sustained else None,
                switches_into_sustained=int(switches[enter - 1]) if sustained and enter else None,
                relapses=int((bits[:-1] & ~bits[1:]).sum()),
                onsets=int(bits[0]) + int((~bits[:-1] & bits[1:]).sum()),
                terminal=bool(bits[-1]))


def examine(i, path):
    with np.load(path) as sample:
        layout = sample["x"].reshape(30, 30)
        target = sample["y"]
        pred = sample["logits"].argmax(-1)
        stopped = bool(sample["stopped"])
    opened = layout.flatten() == 2
    length, total, start, goal = shortest(layout)
    required = forced_membership(layout, start, goal, length, total)
    forced = required != 0
    assert (target[forced] == required[forced]).all()
    assert valid_solution(layout, target.reshape(30, 30), length, start, goal)
    status = {}
    seen = set()
    last, returns = None, 0
    valid = []
    for board in pred:
        key = board.tobytes()
        if key not in status:
            status[key] = valid_solution(layout, board.reshape(30, 30), length, start, goal)
        if key != last and key in seen:
            returns += 1
        seen.add(key)
        last = key
        valid.append(status[key])
    valid = np.array(valid, dtype=bool)
    exact = (pred == target).all(1)
    forced_errors = (pred[:, forced] != target[forced]).sum(1)
    assert (valid[exact]).all() and not forced_errors[valid].any()
    flips = pred[1:] != pred[:-1]
    open_switches = flips[:, opened].sum(1)
    comparisons = dict(reference=episode(exact, open_switches),
                       shortest=episode(valid, open_switches),
                       forced=episode(forced_errors == 0, flips[:, forced].sum(1)))
    row = dict(id=i, sha=hashlib.sha256(path.read_bytes()).hexdigest(), steps=len(pred), halted=stopped,
               shortest_count=total, open=int(opened.sum()), required_on=int((required == 5).sum()),
               required_off=int((required == 2).sum()), optional=int((opened & ~forced).sum()),
               forced_errors_end=int(forced_errors[-1]), returns=returns, distinct=len(seen),
               open_multiple_switches=int((flips[:, opened].sum(0) >= 2).sum()),
               forced_multiple_switches=int((flips[:, forced].sum(0) >= 2).sum()),
               max_simultaneous_open_switches=int(open_switches.max(initial=0)),
               exact_while_valid=int(exact.sum()), valid_without_reference_steps=int((valid & ~exact).sum()),
               **comparisons)
    for t in (4, 8, 20, 100):
        if len(pred) >= t:
            row[str(t)] = dict(shortest=bool(valid[t - 1]), reference=bool(exact[t - 1]),
                               forced_errors=int(forced_errors[t - 1]), forced_correct=int(forced.sum()) - int(forced_errors[t - 1]),
                               later_forced_switches=int(flips[t - 1:, forced].any(0).sum()))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    prior = HERE.parent / "anchor_revision"
    observed = json.loads((args.archive / "manifest.json").read_text())
    with gzip.open(prior / "maze_followup_results.json.gz") as ledger:
        assert observed == json.load(ledger)["manifest"]
    previous = json.loads((prior / "maze_followup_validity.json").read_text())["rows"]
    rows = [examine(i, args.archive / f"row-{i}.npz") for i in range(4, 64)]
    for old, new in zip(previous, rows):
        assert old["id"] == new["id"] and old["valid"] == new["shortest"]["terminal"]
        assert old["exact"] == new["reference"]["terminal"]
    summary = {}
    for key in ("reference", "shortest", "forced"):
        records = [r[key] for r in rows]
        summary[key] = dict(ever=sum(r["first"] is not None for r in records),
                            retained=sum(r["terminal"] for r in records),
                            any_relapse=sum(r["relapses"] > 0 for r in records),
                            late_sustained_20=sum((r["sustained"] or 0) > 20 for r in records),
                            late_sustained_100=sum((r["sustained"] or 0) > 100 for r in records),
                            multi_switch_sustained=sum((r["switches_into_sustained"] or 0) > 1 for r in records))
    summary.update(returns=sum(bool(r["returns"]) for r in rows),
                   forced_open=sum(r["required_on"] + r["required_off"] for r in rows),
                   optional_open=sum(r["optional"] for r in rows),
                   final_forced_errors=sum(r["forced_errors_end"] for r in rows),
                   invalid_but_no_forced_errors=sum(not r["shortest"]["terminal"] and not r["forced_errors_end"] for r in rows))
    result = dict(protocol=hashlib.sha256((HERE / "maze_protocol.md").read_bytes()).hexdigest(),
                  source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  summary=summary, rows=rows)
    args.out.write_bytes(gzip.compress(json.dumps(result, separators=(",", ":")).encode(), mtime=0))
    print(summary)


if __name__ == "__main__":
    main()
