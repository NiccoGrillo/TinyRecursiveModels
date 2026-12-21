"""Stage the secondary controls alongside the identical Sudoku runner."""
import argparse
from pathlib import Path
import shutil

from . import sudoku_stage
from .analyze import HERE, sha


def stage(dest):
    sudoku_stage.stage(dest)
    for file,target in (("content.py","experiments/robustness/content.py"), ("CONTENT.md","CONTENT.md"),
                        ("content.slurm","evaluate.slurm"), ("content.sh","queue.sh")):
        shutil.copyfile(HERE/file,dest/target)
    files=sorted(p for p in dest.rglob("*") if p.is_file() and p.name!="hashes.txt")
    lines=[f"{sha(p)}  {p.relative_to(dest)}\n" for p in files]
    (dest/"hashes.txt").write_text("".join(lines))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dest",type=Path)
    stage(p.parse_args().dest)
