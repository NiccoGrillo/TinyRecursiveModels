"""Flat Isambard stage for the paired fresh Maze evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from experiments.official_eval.maze_stage import sources as official
from experiments.robustness import maze_generate as g

HERE = Path(__file__).resolve().parent


def sources():
    files = official()
    files["official_maze.py"] = files.pop("maze.py")
    files["maze.py"] = HERE / "maze_run.py"
    files["maze_generate.py"] = HERE / "maze_generate.py"
    files["generate.cpp"] = g.SOURCE
    files["validate.py"] = Path(g.audit.__file__)
    return files


def stage(destination, challenge):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    files = sources()
    challenge = Path(challenge)
    files["challenge.csv"] = challenge / "challenge.csv"
    files["challenge.json"] = challenge / "challenge.json"
    manifest = json.loads(files["challenge.json"].read_text())
    if (manifest["sha"] != g.digest(files["challenge.csv"]) or manifest["n_natural"] != g.COUNT
            or manifest["n_pairs"] != g.PAIRED or manifest["excluded_sha"] != g.EXCLUSIONS
            or manifest["generator"] != g.digest(files["maze_generate.py"])
            or manifest["sampler"] != g.digest(g.SOURCE)
            or manifest["audit"] != g.digest(files["validate.py"]) or not manifest["d4_disjoint"]):
        raise ValueError("dataset manifest mismatch")
    lines = []
    for name, path in sorted(files.items()):
        target = destination / name
        shutil.copyfile(path, target)
        lines.append(f"{hashlib.sha256(target.read_bytes()).hexdigest()}  {name}\n")
    (destination / "hashes.txt").write_text("".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("challenge", type=Path)
    args = parser.parse_args()
    stage(args.out, args.challenge)
