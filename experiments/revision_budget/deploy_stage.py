"""Assemble an isolated evaluation package, never a training or data mount."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from ..replication.stage import manifest, stage as base_stage
from .stage import BASE_SHA, originals, training_code

HERE = Path(__file__).resolve().parent
FRESH_SHA = "652bcc3749d9a9af778cd4c834a9545dd0edbb803a7a47ea485a75fa3ae213e8"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(out):
    """Use the original network and source replay with both budgets' final EMAs."""
    out = Path(out)
    pinned = originals()
    old = {}
    for seed, fits in pinned.items():
        old[seed] = {}
        for arm, item in fits.items():
            short = {k:item[k] for k in ("job", "config", "done", "schedule", "checkpoint")}
            old[seed][arm] = dict(short, prefix=item["schedule"])
    fresh = HERE/"evidence/fresh.json"
    if digest(fresh) != FRESH_SHA:
        raise ValueError("fresh audit changed")
    base_stage(out, "revision")
    if digest(out/"hashes.txt") != BASE_SHA:
        raise ValueError("inference source differs from the original training source")
    files = [*out.glob("*.py"), out/"run.slurm", out/"LOCK.md", out/"validation.json"]
    short = {p.name:digest(p) for p in files}
    extended = training_code()
    if set(short) != set(extended) or {k for k in short if short[k] != extended[k]} != {
            "LOCK.md", "run.slurm", "revision.py", "revise.py"}:
        raise ValueError("unapproved training source changes")
    expected = dict(old=old, code={"8000":short, "16000":extended})
    (out/"expected.json").write_text(json.dumps(expected, sort_keys=True, indent=2)+"\n")
    (out/"hashes.txt").unlink()
    shutil.copyfile(fresh, out/"fresh.json")
    shutil.copyfile(HERE.parent/"answer_revision/revision_eval.py", out/"revision_eval.py")
    shutil.copyfile(HERE.parent/"prefix_memory/metrics.py", out/"metrics.py")
    for name in ("evaluate.py", "evaluate.sh", "evaluate.slurm", "EVALUATION.md", "report.py"):
        shutil.copyfile(HERE/name, out/name)
    manifest(out)


def evaluation_code():
    """Exact flat manifest mapping expected in each evaluation receipt."""
    with TemporaryDirectory() as work:
        root = Path(work)/"budgeteval1"
        stage(root)
        return {f.name:digest(f) for f in root.iterdir() if f.name != "hashes.txt"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    stage(parser.parse_args().out)
