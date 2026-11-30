"""Post hoc naked/hidden singles capability on the same certified inputs."""
import argparse
import hashlib
import json
from pathlib import Path

from experiments.parallel_hypotheses_casesearch.study import Trace, candidates, close, solved


def evaluate(row):
    results = []
    for grid in row["solutions"]:
        board = row["board"].copy()
        pivot = row["pivot"]
        board[pivot] = grid[pivot]
        state = candidates(board)
        trace = Trace(cap=1000)
        assert close(state, trace)
        assert all(mask & (1 << (digit - 1)) for mask, digit in zip(state, grid))
        results.append(dict(exact=solved(state), sweeps=trace.sweeps))
    return dict(id=row["id"], worlds=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("data", "manifest", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    data = args.data.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert digest == json.loads(args.manifest.read_text())["pairs_sha256"]
    rows = [evaluate(row) for row in json.loads(data)]
    args.out.write_text(json.dumps(dict(rows=rows, data_sha=digest,
        both=sum(all(w["exact"] for w in row["worlds"]) for row in rows),
        individuals=sum(w["exact"] for row in rows for w in row["worlds"]))) + "\n")
