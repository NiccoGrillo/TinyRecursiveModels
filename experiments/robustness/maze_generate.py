"""Generate held-out natural Maze pairs and induced unique-shortest-path variants.

Run with -m experiments.robustness.maze_generate DIRECTORY. No model inputs.
Only DIRECTORY receives generated files. Uses the existing C++ random-layout
sampler and an independent reverse BFS audit of each output.
"""
import argparse
from collections import deque
import csv
import hashlib
import json
from pathlib import Path
import random
import subprocess
import tempfile

from experiments.maze_transfer import validate as audit

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "ph-energy"
SOURCE = HERE.parent / "maze_transfer" / "generate.cpp"
COUNT, PAIRED = 3072, 1024
SEED = 52092117
ROUTES = 52092153
# All archived Maze CSV files, including official train/test and previous probes.
EXCLUSIONS = {
    "branch/dev.csv": "a97c3fb3dec4a609fc3b622c81b85a2ff4d48df333c4f8b1d0f8a93b21188a4b",
    "branch/test.csv": "0edd62ba1bb0b5344029f5d918907eefc5d6a54622e0ade9c34db344ff80001a",
    "branch/train.csv": "4e92f2132c189fc8f2bd6c5fbdf0d3e9dad65e41477b8b7ae2e1ae32900a0c61",
    "decision/generation.csv": "578f34eb377de62e910ae9b33197ed7fdec24cb539b7715043fe557e23e98ef9",
    "decision/test.csv": "823b99612fed3e8c0a3b12e694b619e519c085e91938183d2f68f87b548e69d7",
    "decision/value.csv": "92db265f3cae4edfa0a431a35ff0efe8875aad52ff02cb0cb70c821e91076af6",
    "long-reader/test.csv": "f0d362f4438d94284859b25d570c2c0efabed45b14adb340099eb0763eee8a35",
    "maze/test.csv": "5120d52088fb3f8036e62e90103808a79ba58847d8601f9451f40991b0903a62",
    "maze/train.csv": "25f9e39b5aee16967da41ba63b2d1d75cf608c2360d8a1419d827f9859dbafa0",
    "maze-transfer-check.csv": "e2a9744ad05956dabb59d504b1069ee7250b2e309ddc82748c264cea7adf5246",
    "maze-transfer-dev.csv": "e2a9744ad05956dabb59d504b1069ee7250b2e309ddc82748c264cea7adf5246",
    "maze-transfer-prefix.csv": "fd2802c511aa5a87fa4099011caf2ad717c77bfa2fff0b795269ac4d0b0a4550",
    "prefix/dev.csv": "6f90d24d5457562623f9459e7a9754613fb3a522093a87c73808a334916e28a9",
    "prefix/test.csv": "42f262e64acb4b4cb51713efb94832b962eebc47dd878603f1a20a477e3a85a8",
    "prefix/train.csv": "e999b657cc6ebc17a4eff2e128170757d584d4ee78bc69065c487c265e9b3c4a",
    "rank-test.csv": "a9339d06509c36912e9c9c600f3aa0a4952092360fdf57c70dacb38f3e62dd06",
    "reader-test.csv": "a0752c55c81bc4f180d8e0952f85659e67d54c9265292872cc3919ff5ddd4e76",
    "replication/budget.csv": "09d865585b98c559da8e4671e3abddc1e7ab40fdb7df796d422c382bc0443680",
    "replication/diverse.csv": "cb186687f44ad3c96e87ca16426bf45b74ca9f1962c92c11bffaab7fabdc7b15",
    "replication/family.csv": "cbe434e04415b507e71c60bf540be99c48a3ef57e286419fbf69ca6acb7c0c1d",
    "replication/frontier.csv": "6ff12380d4768aeca30173cb8804be904acaa697af4edec6c91f9f28e2852fd0",
    "replication/revise.csv": "0e501df21bbd5ca3113343dafd101ce1041cf26bd775f5bfff8fb8851f900246",
    "replication/test.csv": "042b968e8853da0b0b49c51ca65f9ac62730bdbe31042b69a5e48f9491d14255",
    "transfer.csv": "610b37ff1b7b34a3f5111e378d1f866297f130778336a087784cb755a22e5c5c",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(q):
    if len(q) != 900 or set(q) - set("# SG"):
        raise ValueError("unexpected question")
    return hashlib.sha256(audit.wall_key(q.encode("ascii").translate(audit.WALLS))).digest()


def exclude(root):
    seen, counts = set(), {}
    for name, sha in EXCLUSIONS.items():
        path = root / name
        if digest(path) != sha:
            raise ValueError(f"{name} digest differs from the frozen exclusion manifest")
        count = 0
        with path.open(newline="") as src:
            for row in csv.DictReader(src):
                seen.add(key(row["question"]))
                count += 1
        counts[name] = count
    return seen, counts


def unique_variant(q, rng):
    """Sample a shortest route uniformly, close every possible first divergence.

    Shortest routes always decrease distance to G by one. Blocking only the
    alternative next cells along this route leaves it intact. Hence no shortest
    path can deviate, although disconnected alternatives or longer paths may
    remain. This intervention also changes wall density and local topology.
    """
    goal, pos = q.index("G"), q.index("S")
    d, ways = [-1]*900, [0]*900
    d[goal], ways[goal] = 0, 1
    pending = deque([goal])
    while pending:
        p = pending.popleft()
        for v in audit.NEIGHBORS[p]:
            if q[v] == "#":
                continue
            if d[v] < 0:
                d[v] = d[p]+1
                pending.append(v)
            if d[v] == d[p]+1:
                ways[v] += ways[p]
    if ways[pos] < 2:
        raise ValueError("expected at least two shortest routes")
    edited = list(q)
    path = []
    while pos != goal:
        options = [v for v in audit.NEIGHBORS[pos] if d[v] == d[pos]-1]
        draw, chosen = rng.randrange(ways[pos]), None
        for v in options:
            if chosen is None and draw < ways[v]:
                chosen = v
            else:
                edited[v] = "#"
            draw -= ways[v]
        if chosen is None or edited[chosen] == "#":
            raise ValueError("route sampling failed")
        pos = chosen
        if pos != goal:
            path.append(pos)
    x = "".join(edited)
    for p in path:
        edited[p] = "o"
    return x, "".join(edited)


def build(raw, out, seen, n=COUNT, paired=PAIRED):
    if not 0 < paired <= n:
        raise ValueError("invalid number of pairs")
    rng = random.Random(ROUTES)
    base, variants, details = [], [], []
    for row in csv.DictReader(raw):
        x, y, rating = (row[k] for k in ("question", "answer", "rating"))
        facts, ways = audit.check_route(x, y, rating)
        if ways == 1:
            continue
        base.append(("", x, y, rating))
        details.append(dict(ways=str(ways), **facts))
        questions = [x]
        if len(base) <= paired:
            vx, vy = unique_variant(x, rng)
            variant, count = audit.check_route(vx, vy, rating)
            if count != 1 or any(x.index(s) != vx.index(s) for s in "SG"):
                raise ValueError("invalid intervention")
            variants.append(("", vx, vy, rating))
            questions.append(vx)
            details[-1].update(walls_added=variant["walls"]-facts["walls"], variant_turns=variant["turns"])
        for question in questions:
            h = key(question)
            if h in seen:
                raise ValueError("wall overlap within/across tests or training")
            seen.add(h)
        if len(base) == n:
            break
    if len(base) != n:
        raise ValueError("too few eligible pairs")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["source", "question", "answer", "rating"])
    writer.writerows(base + variants)
    return details


def generate(dst, root=DATA, workers=4):
    dst.mkdir(exist_ok=True, parents=True)
    data = dst / "challenge.csv"
    manifest = dst / "challenge.json"
    if data.exists() or manifest.exists():
        raise ValueError("use a new output directory")
    with tempfile.TemporaryDirectory(dir=dst) as scratch:
        exe = Path(scratch) / "generate"
        subprocess.run(["c++", "-std=c++17", "-O3", "-pthread", str(SOURCE), "-o", str(exe)], check=True)
        raw = Path(scratch) / "examples.csv"
        with raw.open("wb") as stream:
            subprocess.run([str(exe), str(SEED), str(COUNT+16), str(workers)], check=True, stdout=stream)
        seen, counts = exclude(root)
        num = len(seen)
        with raw.open(newline="") as rows, data.open("x", newline="") as out:
            details = build(rows, out, seen)
    report = dict(sha=digest(data), sampler=digest(SOURCE), audit=digest(Path(audit.__file__)),
                  generator=digest(Path(__file__)), seed=SEED, route_seed=ROUTES, n_pairs=PAIRED, n_natural=COUNT,
                  order=["natural", "induced_unique"], excluded_sha=EXCLUSIONS,
                  excluded_rows=counts, excluded_masks=num, d4_disjoint=True, layouts=details)
    manifest.write_text(json.dumps(report, sort_keys=True, indent=2)+"\n")
    print(f"{COUNT} natural + {PAIRED} paired variants against {num} distinct previous wall masks, SHA-256 {report['sha']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    generate(args.destination, args.root, args.workers)
