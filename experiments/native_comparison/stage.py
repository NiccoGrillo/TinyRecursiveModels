"""Stage just the frozen inference code and identifiers into a new directory."""
import argparse
import hashlib
from pathlib import Path
import shutil


HERE = Path(__file__).resolve().parent


def sources():
    files = {"value.json": HERE.parent/"marginal_value"/"evidence"/"fresh.json"}
    for package, names in (
        ("native_comparison", "native.py native.slurm queue_native.sh README.md confidence.py CONFIDENCE.md"),
        ("live_budget", "live.py adaptive.py"),
        ("answer_archive", "reader.py budget.py collect.py"),
        ("history_control", "history.py"),
        ("prefix_memory", "metrics.py io_utils.py"),
        ("conditional_paths", "branches.py feedback.py proposal.py"),
        ("conditional_paths/evidence", "validation.json"),
        ("alternative_descent", "backbone.py"),
    ):
        for name in names.split():
            if name in files:
                raise ValueError(f"duplicate staged filename {name}")
            files[name] = HERE.parent/package/name
    return files


def stage(destination):
    destination = Path(destination)
    destination.mkdir(parents=True)
    lines = []
    for name, source in sorted(sources().items()):
        path = destination/name
        shutil.copyfile(source, path)
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n")
    (destination/"hashes.txt").write_text("".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    stage(parser.parse_args().out)
