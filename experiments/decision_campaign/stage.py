"""Verify the frozen source packages, optionally rebuilding them outside Git."""
import argparse
import hashlib
from pathlib import Path
import shutil


HERE = Path(__file__).resolve().parent
PACKAGES = HERE/"packages"
SHARED = {
    "decision_campaign": "decision.slurm queue.sh evaluate.sh evaluate.slurm sequence.sh sequence.slurm dualvalue.sh dualvalue.slurm",
    "alternative_descent": "backbone.py",
    "conditional_paths": "branches.py feedback.py proposal.py",
    "history_control": "history.py",
    "answer_archive": "budget.py collect.py reader.py",
    "prefix_memory": "io_utils.py metrics.py",
    "live_budget": "live.py adaptive.py PLAN.md",
    "paired_generation": "pg.py pg_cache.py pg_eval.py pg_model.py pg_rollout.py LOCK.md",
    "marginal_value": "value.py priority.py rollout.py VALUE.md value.slurm queue_value.sh",
    "grid_reader": "grid.slurm submit.sh",
}
SOURCES = {k: HERE.parent/folder/k for folder, files in SHARED.items() for k in files.split()}
SOURCES.update({"run.slurm": HERE/"decision.slurm",
                "validation.json": HERE.parent/"conditional_paths/evidence/validation.json",
                "value.json": HERE.parent/"marginal_value/evidence/fresh.json"})


def files(tag):
    manifest = PACKAGES/(tag+".sha256")
    for line in manifest.read_text().splitlines():
        checksum, name = line.split("  ")
        if name.startswith(("models/", "experiments/")):
            path = HERE.parents[1]/name
        elif name == "fresh.json":
            folder = "paired_generation" if tag == "eval1" else "live_budget"
            path = HERE.parent/folder/"evidence"/name
        else:
            path = SOURCES[name]
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"{tag}: {path} changed")
        yield path, name
    yield manifest, "hashes.txt"


def build(tag, target):
    content = list(files(tag))
    if target is not None:
        root = target/tag
        root.mkdir(parents=True)
        for src, name in content:
            dst = root/name
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dst)
    return len(content)-1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    for entry in sorted(PACKAGES.glob("*.sha256")):
        print(entry.stem, build(entry.stem, args.out), "verified")
