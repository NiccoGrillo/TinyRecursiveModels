"""Stage only the two training arms, starting from the exact revise1 package."""
import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from ..answer_revision import report as old
from ..replication.stage import manifest, stage as base_stage

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"replication/packages/revise1.txt"
BASE_SHA = "acc3364a6043d69eda86eb68531ce137bca215393f3b388dda1361fc36f55d93"
ORIGINALS_SHA = "d2b2e9e92da7b3a8e52859946de07c3bd31051f4ebc7f5f6434cf083ade94069"
PACKAGE_SHA = "196affd8fb530756c9d3fd17ed82e3e8b8aed5abdc09f7e66eeb1c6101114738"
STEPS = 16000
CHECKS = (*old.CHECKS, 12000, STEPS)


def originals():
    """Revalidate the locked old training artifacts. Never open benchmark scores."""
    path = HERE/"originals.json"
    old.require(old.sha(path) == ORIGINALS_SHA, "old signatures changed")
    pinned, prior = old.read(path), old.training()
    old.require(prior["complete"], "missing original fits")
    for seed, arms in pinned.items():
        for arm, ref in arms.items():
            saved = prior["fits"][seed][arm]
            root = old.EVIDENCE/"jobs"/saved["job"]
            hashes = {k: saved[k] for k in ("job", "audit", "checkpoint", "schedule", "config")}
            hashes.update(done=old.sha(root/"done.json"), log=old.sha(root/"train.jsonl"))
            old.require(hashes == ref, "old fit changed")
    return pinned


def substitute(path, before, after):
    source = path.read_text()
    old.require(source.count(before) == 1, f"source drift in {path.name}")
    path.write_text(source.replace(before, after))


def stage(out):
    """Create a fresh bundle, refusing both upstream drift and existing destinations."""
    out = Path(out)
    pinned = originals()
    prefix = {int(s): a["paired"]["schedule"] for s, a in pinned.items()}
    base_stage(out, "revision")
    old.require(old.sha(BASE) == old.sha(out/"hashes.txt") == BASE_SHA, "revise1 source changed")
    (out/"hashes.txt").unlink()
    (out/"revision.sh").unlink()
    for src, dst in (("budget.slurm", "run.slurm"), ("PLAN.md", "LOCK.md"),
                     ("submit.sh", "submit.sh"), ("originals.json", "originals.json")):
        shutil.copyfile(HERE/src, out/dst)
    substitute(out/"revision.py", "STEPS, BATCH, RESERVED = 8000, 8, 8192",
               f"STEPS, BATCH, RESERVED = {STEPS}, 8, 8192")
    substitute(out/"revision.py", f"CHECKS = {old.CHECKS}", f"CHECKS = {CHECKS}")
    driver = out/"revise.py"
    substitute(driver, "run.parent/args[0]", 'run.parents[1]/"audit"/args[0]')
    substitute(driver, "        seen.index_add_(",
               "        if t == 8000:\n"
               "            prefix_sha = schedule.hexdigest()\n"
               f'            check(prefix_sha == {prefix!r}[seed], "different 8000 step schedule")\n'
               "        seen.index_add_(")
    substitute(driver, "if t in CHECKS:\n            fitted =", "if t == STEPS:\n            fitted =")
    substitute(driver, "steps=STEPS,schedule_sha=schedule.hexdigest(),",
               "steps=STEPS,prefix_sha=prefix_sha,schedule_sha=schedule.hexdigest(),")
    manifest(out)
    old.require(old.sha(out/"hashes.txt") == PACKAGE_SHA, "budget1 source changed")


def package():
    """Return the manifest and the exact code signature written by io_utils.sources."""
    with TemporaryDirectory() as work:
        root = Path(work)/"budget1"
        stage(root)
        paths = sorted([*root.glob("*.py"), root/"run.slurm", root/"LOCK.md", root/"validation.json"])
        return (root/"hashes.txt").read_bytes(), {p.name: old.sha(p) for p in paths}


def training_code():
    return package()[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    stage(parser.parse_args().out)
