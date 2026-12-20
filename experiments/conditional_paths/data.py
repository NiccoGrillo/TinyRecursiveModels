"""Audit generated Maze splits without model access. Reuse the independent BFS validator."""
import argparse
import hashlib
import json
from pathlib import Path

from ..maze_transfer.validate import audit_file, exclusion_masks, TRAIN_SHA
from ..energy_transfer.data import READER, TEST, masks

SPLITS = {"train": (8051201, 65536), "dev": (8051197, 1024), "test": (8051207, 16384)}
PRIOR = {
    "prefix/train.csv": (32768, "e999b657cc6ebc17a4eff2e128170757d584d4ee78bc69065c487c265e9b3c4a"),
    "prefix/dev.csv": (1024, "6f90d24d5457562623f9459e7a9754613fb3a522093a87c73808a334916e28a9"),
    "prefix/test.csv": (8192, "42f262e64acb4b4cb51713efb94832b962eebc47dd878603f1a20a477e3a85a8"),
    "maze-transfer-dev.csv": (256, "e2a9744ad05956dabb59d504b1069ee7250b2e309ddc82748c264cea7adf5246"),
    "transfer.csv": (12800, TEST),
    "reader-test.csv": (4000, READER),
    "rank-test.csv": (25000, "a9339d06509c36912e9c9c600f3aa0a4952092360fdf57c70dacb38f3e62dd06"),
}


def audit(old, new):
    with (old/"maze"/"test.csv").open("rb", buffering=0) as ref:
        exclude = exclusion_masks(ref)
    _, original, _ = audit_file(old/"maze"/"train.csv", exclude, 1000, TRAIN_SHA)
    exclude |= original
    for name, (size, sha) in PRIOR.items():
        path = old/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"{name} digest")
        walls = masks(path)
        if len(walls) != size:
            raise ValueError(f"{name} count")
        exclude |= walls
    report = {}
    for name, (seed, size) in SPLITS.items():
        result, keys, _ = audit_file(new/(name+".csv"), exclude, size)
        report[name] = dict(seed=seed, excludes=len(exclude), **result)
        exclude |= keys
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(audit(a.old, a.new), indent=2, allow_nan=False)+"\n")
