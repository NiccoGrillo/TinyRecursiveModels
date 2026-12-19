"""Train-only audit of a label transform. No model imports, no relabeling."""
import argparse
import csv
import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np


def transformed(items):
    return [np.rot90(a, k, axes=(1, 2)) for a in (items, items[:, :, ::-1]) for k in range(4)]


def convention(grid):
    # Distances measured backward from goal. Greedy choice follows the
    # published directional order at the start of each remaining suffix.
    grid = np.pad(grid, 1, constant_values=1)
    s = int(np.flatnonzero(grid == 3)[0])
    t = int(np.flatnonzero(grid == 4)[0])
    w = grid.shape[1]
    near = lambda u: (u+w,u-1,u+1,u-w)
    cell = grid.reshape(-1).tolist()
    assert np.all(grid[[0,-1]] == 1) and np.all(grid[:,[0,-1]] == 1)
    dist = [-1]*len(cell)
    dist[t] = 0
    q = deque([t])
    while q:
        u = q.popleft()
        for v in near(u):
            if cell[v] != 1 and dist[v] < 0:
                q.append(v)
                dist[v] = dist[u]+1
    assert dist[s] > 0
    while s != t:
        s = next(v for v in near(s) if dist[v] == dist[s]-1)
        if s != t:
            cell[s] = 5
    return np.array(cell, dtype=np.int8).reshape(grid.shape)[1:-1,1:-1]


def audit(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == '25f9e39b5aee16967da41ba63b2d1d75cf608c2360d8a1419d827f9859dbafa0'
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    x, y = [np.array([['# SGo'.index(c)+1 for c in r[key]] for r in rows],
                     dtype=np.int8).reshape(1000,30,30) for key in ('question','answer')]
    counts, cells = [], []
    for vx, vy in zip(transformed(x), transformed(y)):
        expected = np.stack([convention(v) for v in vx])
        delta = (expected != vy).sum((1,2))
        counts.append(int((delta==0).sum()))
        cells.append(int(delta.sum()))
    assert counts[0] == 1000
    return dict(train_sha=digest, rows=len(x), agrees=counts, differs=8000-sum(counts),
                changed_cells=cells, total_changed=sum(cells))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.train), indent=2))
