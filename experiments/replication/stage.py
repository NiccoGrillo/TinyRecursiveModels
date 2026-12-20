"""Create a closed, hash-addressed source package outside the checkout."""
import argparse
import hashlib
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"


def copy(directory, package, names):
    directory.mkdir(parents=True, exist_ok=True)
    for name in names.split():
        dst = directory / name
        if dst.exists():
            raise ValueError(f"source collision {dst}")
        shutil.copyfile(EXP / package / name, dst)


def manifest(root):
    paths = sorted(p for p in root.rglob("*") if p.is_file())
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n" for p in paths]
    (root / "hashes.txt").write_text("".join(lines))


def stage(root, mode, external=None):
    root.mkdir(parents=True)
    shutil.copyfile(EXP / "replication" / ("recovery.slurm" if mode == "measure" else f"{mode}.slurm"), root / "run.slurm")
    if mode == "family":
        if external is None:
            raise ValueError("use --external with the pinned EBR source tree")
        copy(root, "replication", "family.sh")
        copy(root, "family_transfer", "PLAN.md transfer.py controls.py")
        copy(root, "reader_challenge", "challengers.py")
        copy(root, "answer_archive", "reader.py budget.py")
        copy(root, "prefix_memory", "metrics.py")
        for pkg, file in (("evaluators", "maze_path.py"), ("dataset", "common.py")):
            (root/pkg).mkdir()
            for name in (file, "__init__.py"):
                shutil.copyfile(external/pkg/name, root/pkg/name)
        manifest(root)
        return
    copy(root, "replication", "submit.sh")
    flat = root / "maze" if mode == "replication" else root
    copy(flat, "answer_archive", "reader.py budget.py")
    copy(flat, "history_control", "history.py")
    if mode == "replication":
        copy(flat, "reader_challenge", "challenge.py challengers.py PLAN.md")
        grid = root / "grid"
        for package, files in (
            ("branch_controls", "__init__.py PLAN.md cohort.json policies.py run.py"),
            ("grid_reader", "__init__.py panel.py"),
            ("answer_archive", "reader.py"),
            ("decision_stability", "model.py"),
        ):
            copy(grid / "experiments" / package, package, files)
        for src in sorted((ROOT / "models").rglob("*.py")):
            dst = grid / src.relative_to(ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        manifest(grid)
    elif mode in ("recovery", "measure"):
        copy(flat, "paired_generation", "pg.py pg_cache.py pg_model.py pg_rollout.py")
        copy(flat, "conditional_paths", "branches.py feedback.py proposal.py")
        copy(flat, "conditional_paths/evidence", "validation.json")
        copy(flat, "alternative_descent", "backbone.py")
        copy(flat, "prefix_memory", "io_utils.py")
        copy(flat, "recovery_generator", "recovery.py prior.py LOCK.md")
        if mode == "measure":
            copy(flat, "recovery_generator", "recovery_eval.py")
            copy(flat, "recovery_generator/evidence", "fresh.json")
            copy(flat, "paired_generation", "pg_eval.py")
            copy(flat, "prefix_memory", "metrics.py")
            for ext in ("sh", "slurm"):
                shutil.copyfile(EXP / "replication" / f"measure.{ext}", root / f"evaluate.{ext}")
    else:
        raise ValueError(mode)
    manifest(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("replication", "recovery", "measure", "family"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--external", type=Path)
    args = parser.parse_args()
    stage(args.root, args.mode, args.external)
