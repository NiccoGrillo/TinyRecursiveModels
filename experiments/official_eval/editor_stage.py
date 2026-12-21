"""Assemble the already trained editor inference code for the official test."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from ..replication.stage import manifest
from ..revision_budget.deploy_stage import stage as original
from .maze_stage import sources

HERE = Path(__file__).resolve().parent


def stage(destination):
    destination = Path(destination)
    destination.mkdir(parents=True)
    with TemporaryDirectory() as work:
        old = Path(work)/"editor"
        original(old)
        for source in [*old.glob("*.py"), old/"validation.json", old/"expected.json"]:
            shutil.copyfile(source, destination/source.name)
    files = sources()
    for name in ("maze.py", "adaptive.py", "confidence.py", "engine.py", "paths.py",
                 "priority.py", "evaluate.slurm", "queue.sh"):
        shutil.copyfile(files[name], destination/name)
    shutil.copyfile(HERE/"editor.py", destination/"editor.py")
    # Rematerialize only identities of the 8k and 16k fits used in the earlier evaluation.
    expected = {}
    for job in ("9733605", "9734794"):
        path = HERE.parent/"revision_budget/evidence/eval/jobs"/job/"evaluation.json"
        report = json.loads(path.read_text())
        expected[str(report["seed"])] = report["fits"]
    (destination/"editor_fits.json").write_text(json.dumps(expected, indent=2, sort_keys=True)+"\n")
    manifest(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    stage(parser.parse_args().out)
