"""Independent CPU audit of an evaluation-only Maze-Hard CSV.

Run from the repository root with
    python3 -B -m experiments.maze_transfer.validate FILE --rows N --out REPORT
        --unique UNIQUE --paths COUNTS

The official test file supplies only the wall mask exclusion set. No test
answers, ratings, predictions or endpoint coordinates enter this audit.
The optional sidecars describe candidates only. Each line corresponds to
one CSV example in order. When all answers have tied optimal alternatives,
each unique flag is zero and the unique stratum is empty.
"""
import argparse
from collections import deque
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics


OFFICIAL = Path(__file__).resolve().parents[3] / 'ph-energy' / 'maze'
TRAIN_SHA = '25f9e39b5aee16967da41ba63b2d1d75cf608c2360d8a1419d827f9859dbafa0'
# SHA-256 of 1,000 row-major binary masks, byte 1 for a wall and 0 otherwise.
TEST_MASK_SHA = '0f862ec70b1b91b0473e1750b21215d189c8352e2c91aa17910fc6c868fb0762'
HEADER = b'source,question,answer,rating\n'
SIDE, CELLS, MIN_VERTICES = 30, 900, 110
WALLS = bytes(int(i == ord('#')) for i in range(256))


def adjacent(pos):
    row, col = divmod(pos, SIDE)
    # D, L, R, U is the documented priority for equally short routes.
    for r, c in ((row+1, col), (row, col-1), (row, col+1), (row-1, col)):
        if 0 <= r < SIDE and 0 <= c < SIDE:
            yield r*SIDE+c


NEIGHBORS = tuple(tuple(adjacent(i)) for i in range(CELLS))


def wall_key(mask):
    """Canonical wall bytes over row reversal, column reversal and transpose."""
    rows = [mask[i:i+SIDE] for i in range(0, CELLS, SIDE)]
    cols = [mask[j::SIDE] for j in range(SIDE)]
    return min(b''.join(axis[::a])[::b] for axis in (rows, cols)
               for a in (1, -1) for b in (1, -1))


def exclusion_masks(stream, n=1000, expected=TEST_MASK_SHA):
    # The pinned CSV has empty source, 900 bytes per grid, three-digit
    # rating and LF termination. Seek past each label and rating without
    # reading or parsing either. Use only a mask, even for the digest.
    stride = 1 + CELLS + 1 + CELLS + 1 + 3 + 1
    if stream.read(len(HEADER)) != HEADER or stream.seek(0, 2) != len(HEADER)+n*stride:
        raise ValueError('unexpected official exclusion file layout')
    digest, keys = hashlib.sha256(), set()
    for i in range(n):
        stream.seek(len(HEADER) + i*stride)
        if stream.read(1) != b',':
            raise ValueError('unexpected official exclusion field offset')
        mask = stream.read(CELLS).translate(WALLS)
        digest.update(mask)
        keys.add(wall_key(mask))
    if digest.hexdigest() != expected:
        raise ValueError('official exclusion wall mask digest mismatch')
    return keys


def check_route(q, answer, rating):
    """Measure distance from G, then walk the first optimal move from S."""
    if len(q) != CELLS or set(q) - set('# SG') or q.count('S') != 1 or q.count('G') != 1:
        raise ValueError('invalid 30 by 30 layout or endpoints')
    if answer.replace('o', ' ') != q:
        raise ValueError('answer changes layout, endpoints or alphabet')
    start, goal = q.index('S'), q.index('G')
    distance, ways = [-1]*CELLS, [0]*CELLS
    distance[goal], ways[goal] = 0, 1
    todo = deque([goal])
    while todo:
        pos = todo.popleft()
        for nxt in NEIGHBORS[pos]:
            if q[nxt] == '#':
                continue
            if distance[nxt] == -1:
                distance[nxt] = distance[pos]+1
                todo.append(nxt)
            if distance[nxt] == distance[pos]+1:
                ways[nxt] += ways[pos]

    vertices = distance[start]+1
    if not vertices:
        raise ValueError('goal unreachable')
    if vertices < MIN_VERTICES:
        raise ValueError('shortest route has fewer than 110 vertices')
    if str(vertices) != rating:
        raise ValueError('rating must equal the shortest route vertex count')
    expected = list(q)
    pos, turns, previous = start, 0, None
    while pos != goal:
        nxt = next(v for v in NEIGHBORS[pos] if distance[v] == distance[pos]-1)
        direction = nxt-pos
        turns += int(previous is not None and direction != previous)
        previous, pos = direction, nxt
        if pos != goal:
            expected[pos] = 'o'
    if answer != ''.join(expected):
        raise ValueError('answer differs from the canonical shortest route')
    manhattan = abs(start//SIDE-goal//SIDE) + abs(start%SIDE-goal%SIDE)
    return dict(vertices=vertices, walls=q.count('#'), manhattan=manhattan, turns=turns,
                log2_shortest_paths=math.log2(ways[start])), ways[start]


def describe(values):
    return dict(mean=round(statistics.fmean(values), 5), sd=round(statistics.pstdev(values), 5),
                min=min(values), median=statistics.median(values), max=max(values))


def audit_file(path, excluded, rows=None, expected_sha=None):
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if expected_sha and sha != expected_sha:
        raise ValueError('official train digest mismatch')
    reader = csv.reader(io.StringIO(raw.decode('utf-8'), newline=''), strict=True)
    if next(reader, None) != HEADER.decode().strip().split(','):
        raise ValueError('unexpected CSV header')
    keys, metrics, counts = set(), [], []
    for i, record in enumerate(reader, 1):
        try:
            if len(record) != 4:
                raise ValueError('expected four CSV fields')
            _, q, answer, rating = record
            result, count = check_route(q, answer, rating)
            key = wall_key(q.encode('ascii').translate(WALLS))
            if key in keys:
                raise ValueError('duplicate D4 wall geometry within file')
            if key in excluded:
                raise ValueError('D4 wall geometry overlaps an official split')
            keys.add(key)
            metrics.append(result)
            counts.append(count)
        except ValueError as exc:
            raise ValueError(f'{path.name}, example {i}: {exc}') from exc
    if not metrics or (rows is not None and rows != len(metrics)):
        raise ValueError(f'unexpected row count {len(metrics)} in {path.name}')
    summary = {k: describe([m[k] for m in metrics]) for k in metrics[0]}
    summary['wall_fraction'] = round(sum(m['walls'] for m in metrics)/(CELLS*len(metrics)), 6)
    summary['unique_shortest'] = counts.count(1)
    summary['multiple_shortest'] = len(counts) - counts.count(1)
    summary['all_tied'] = 1 not in counts
    summary['min_shortest_paths'] = min(counts)
    summary['max_shortest_paths'] = max(counts)
    return dict(sha256=sha, rows=len(metrics), **summary), keys, counts


def validate(candidate, official=OFFICIAL, rows=None, dev=None):
    train, test = official/'train.csv', official/'test.csv'
    if candidate.samefile(test) or train.samefile(test):
        raise ValueError('the official test file is restricted to wall exclusions')
    with test.open('rb', buffering=0) as f:
        excluded = exclusion_masks(f)
    reference, train_keys, _ = audit_file(train, excluded, 1000, TRAIN_SHA)
    if dev:
        _, development_keys, _ = audit_file(dev, excluded | train_keys, 256,
            "e2a9744ad05956dabb59d504b1069ee7250b2e309ddc82748c264cea7adf5246")
        excluded |= development_keys
    generated, _, counts = audit_file(candidate, excluded | train_keys, rows)
    return dict(candidate=generated, official_train=reference, minimum_vertices=MIN_VERTICES,
                tie_order='DLRU', distinct_d4_walls=True, disjoint_official_walls=True, disjoint_dev_walls=bool(dev)), counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('candidate', type=Path)
    p.add_argument('--official', type=Path, default=OFFICIAL)
    p.add_argument('--rows', type=int, help='Require this exact candidate count')
    p.add_argument('--out', type=Path, help='Write only aggregate statistics and source digests')
    p.add_argument('--unique', type=Path, help='One flag per candidate, 1 for a unique shortest path')
    p.add_argument('--paths', type=Path, help='Exact number of shortest paths per candidate')
    p.add_argument('--dev', type=Path, help='Also exclude the fixed development sample')
    args = p.parse_args()
    seen = [args.candidate, args.official/'train.csv', args.official/'test.csv']
    if args.dev:
        seen.append(args.dev)
    for output in (args.out, args.unique, args.paths):
        if output is not None:
            if any(path.resolve() == output.resolve() or
                   (path.exists() and output.exists() and path.samefile(output)) for path in seen):
                p.error('input and output paths must be distinct')
            seen.append(output)
    result, counts = validate(args.candidate, args.official, args.rows, args.dev)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.out:
        args.out.write_text(json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n')
    if args.unique:
        args.unique.write_bytes(b''.join(b'1\n' if count == 1 else b'0\n' for count in counts))
    if args.paths:
        args.paths.write_bytes(''.join(f'{count}\n' for count in counts).encode('ascii'))


if __name__ == '__main__':
    main()
