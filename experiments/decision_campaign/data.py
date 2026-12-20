"""Audit new data against all previously used wall geometries, including the reader test."""
import argparse
import hashlib
import json
from pathlib import Path

from ..conditional_paths.data import PRIOR, SPLITS, TRAIN_SHA, audit_file, exclusion_masks, masks


def audit(old, source, seed, n, extra=()):
    with (old / "maze/test.csv").open("rb", buffering=0) as ref:
        exclude = exclusion_masks(ref)
    _, official, _ = audit_file(old / "maze/train.csv", exclude, 1000, TRAIN_SHA)
    exclude |= official
    root = Path(__file__).parent.parent
    meta = json.loads((root / "conditional_paths/evidence/validation.json").read_text())
    past = json.loads((root / "history_control/evidence/fresh.json").read_text())["test"]
    previous = {f"branch/{k}.csv": (count, meta[k]["sha256"]) for k, (_, count) in SPLITS.items()}
    previous["long-reader/test.csv"] = (past["rows"], past["sha256"])
    for filename, manifest in extra:
        saved = json.loads(Path(manifest).read_text())["test"]
        previous[filename] = (saved["rows"], saved["sha256"])
    for name, (size, sha) in {**PRIOR, **previous}.items():
        path = old / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"{name} digest")
        walls = masks(path)
        if len(walls) != size:
            raise ValueError(f"{name} size")
        exclude |= walls
    result, _, _ = audit_file(source, exclude, n)
    return dict(test=dict(seed=seed, excludes=len(exclude), **result), previous=previous)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("n", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("--exclude", nargs=2, action="append", default=[])
    args = parser.parse_args()
    args.out.write_text(json.dumps(audit(args.old, args.source, args.seed, args.n, args.exclude),
                                    indent=2, allow_nan=False) + "\n")
