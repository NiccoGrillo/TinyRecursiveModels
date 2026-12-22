"""Materialize a fold driver from the exact archived A1 driver, fail on drift."""
import hashlib
from pathlib import Path
import shutil
import sys

HERE=Path(__file__).parent


def stage(s1,dst):
    if hashlib.sha256((s1/"hashes.txt").read_bytes()).digest()!=hashlib.sha256(
        (HERE/"evidence/s1.sha256").read_bytes()).digest():
        raise ValueError("unknown A1 stage")
    for line in (s1/"hashes.txt").read_text().splitlines():
        h,f=line.split()
        if hashlib.sha256((s1/f).read_bytes()).hexdigest()!=h:
            raise ValueError(f)
    dst.mkdir(mode=0o700)
    for name in ("inputs.txt","train.slurm","LOCK.md"):
        shutil.copyfile(s1/name,dst/name)
    for name in ("folds.py","C7_FOLDS.md","c7_submit.sh"):
        shutil.copyfile(HERE/name,dst/name)
    s=(s1/"solver.py").read_text()
    for old,new in (
        ("SEEDS = (17, 53, 107)","import folds\nSEEDS = folds.SEEDS"),
        ("arrays = prepare(args.train, data)","arrays, fold = folds.prepare(args.train, data, args.seed, prepare, write, sha)"),
        ("train=TRAIN_SHA,split=BUILT","train=TRAIN_SHA,split=fold"),
        ("metadata.total_groups == 1000","metadata.total_groups == 750"),
        ("permutation(1000)[:960]","permutation(750)[:704]"),
        ("if i == 14:","if i == 10:"),
        ("if i > 14:","if i > 10:"),
        ("state.steps_per_epoch==15","state.steps_per_epoch==11"),
        ("--seed 17 --seconds","--seed 701 --seconds"),
    ):
        if s.count(old)!=1:
            raise ValueError("unexpected A1 driver structure "+old)
        s=s.replace(old,new)
    compile(s,"solver.py","exec")
    (dst/"solver.py").write_text(s)
    (dst/"hashes.txt").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(dst.iterdir())))


if __name__=="__main__":
    stage(*map(Path,sys.argv[1:]))
