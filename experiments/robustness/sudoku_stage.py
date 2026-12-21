"""Reproduce the exact code package used on Isambard."""
import argparse
from pathlib import Path
import shutil

from ..official_eval.sudoku_stage import FILES
from .analyze import OUT, HERE, sha, require


def stage(dest):
    dest.mkdir(parents=True, exist_ok=False)
    files = {f:HERE.parents[1]/f for f in (*FILES,"experiments/robustness/sudoku.py")}
    files.update({name:HERE/name for name in ("PLAN.md","evaluate.slurm","queue.sh")})
    lines=[]
    for name,file in sorted(files.items()):
        target=dest/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(file,target)
        lines.append(f"{sha(target)}  {name}\n")
    content="".join(lines)
    require(content==(OUT/"sudoku_stage.sha256").read_text(),"manifest changed")
    (dest/"hashes.txt").write_text(content)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path)
    stage(parser.parse_args().dest)
