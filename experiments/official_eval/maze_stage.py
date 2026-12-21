"""Stage a flat frozen Maze evaluator for the existing native_comparison container."""
import argparse
import hashlib
from pathlib import Path
import shutil

from experiments.native_comparison.stage import sources as native_sources

HERE = Path(__file__).resolve().parent


def sources():
    files = native_sources()
    # No historical jobs or generated test files are inputs to this evaluation.
    keep = {key: value for key, value in files.items()
            if key.endswith(".py") or key == "validation.json"}
    keep.update({
        "engine.py": HERE.parent / "source_diversity/engine.py",
        "paths.py": HERE.parent / "allocation_frontier/paths.py",
        "priority.py": HERE.parent / "marginal_value/priority.py",
        "policy.json": HERE.parent / "marginal_value/evidence/jobs/9707276/17/9707276/policy.json",
        "maze.py": HERE / "maze.py",
        "maze_protocol.md": HERE / "maze_protocol.md",
        "evaluate.slurm": HERE / "evaluate.slurm",
        "queue.sh": HERE / "queue.sh",
    })
    return keep


def stage(destination):
    destination = Path(destination)
    destination.mkdir(parents=True)
    lines = []
    for name, path in sorted(sources().items()):
        target = destination / name
        shutil.copyfile(path, target)
        lines.append(f"{hashlib.sha256(target.read_bytes()).hexdigest()}  {name}\n")
    (destination / "hashes.txt").write_text("".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    stage(parser.parse_args().out)
