"""Clue-only, domain-specific one-query capability baseline, timed on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

from experiments.parallel_hypotheses_worlds.independent_check import solve


def policy(board):
    candidates, nodes = solve(board)
    if len(candidates) != 2:
        raise ValueError("This policy expects a parent with exactly two solutions")
    choice = next(i for i, (a, b) in enumerate(zip(*candidates)) if a != b)
    assert board[choice] == 0
    return choice, {s[choice]: s for s in candidates}, nodes


def evaluate(row):
    start = perf_counter_ns()
    choice, replies, nodes = policy(row["board"])
    elapsed = (perf_counter_ns() - start) / 1e6
    truth = row["solutions"]
    return dict(id=row["id"], cell=choice, informative=truth[0][choice] != truth[1][choice],
                both=all(replies.get(w[choice]) == w for w in truth), ms=elapsed, nodes=nodes)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("data", "manifest", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    raw = args.data.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == json.loads(args.manifest.read_text())["pairs_sha256"]
    rows = [evaluate(row) for row in json.loads(raw)]
    args.out.write_text(json.dumps(dict(rows=rows, data_sha=digest)) + "\n")
