"""Make a closed source package for the official Sudoku evaluation."""
import argparse
import hashlib
from pathlib import Path
import shutil

FILES = (
    "experiments/__init__.py",
    "experiments/official_eval/sudoku.py",
    "experiments/branch_controls/__init__.py",
    "experiments/branch_controls/policies.py",
    "experiments/grid_reader/__init__.py",
    "experiments/grid_reader/panel.py",
    "experiments/answer_archive/__init__.py",
    "experiments/answer_archive/reader.py",
    "experiments/decision_stability/__init__.py",
    "experiments/decision_stability/model.py",
    "models/common.py",
    "models/layers.py",
    "models/sparse_embedding.py",
    "models/recursive_reasoning/trm.py",
)


def stage(dest):
    root = Path(__file__).resolve().parents[2]
    dest.mkdir(parents=True, exist_ok=False)
    lines = []
    for name in sorted(FILES):
        target = dest/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/name, target)
        lines.append(f"{hashlib.sha256(target.read_bytes()).hexdigest()}  {name}\n")
    (dest/"hashes.txt").write_text("".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    stage(parser.parse_args().dest)
