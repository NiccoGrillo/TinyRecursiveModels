#!/usr/bin/env bash
# From the repository root with immutable input bundle and a new destination.
set -euo pipefail
umask 077
[[ $# == 2 || $# == 3 ]]
src=experiments/normalized
dst=$2
bash "$src/mix_stage.sh" "$1" "$dst" "$src/MIX_LOCK.md"
cp "$src"/{C10_LOCK.md,c10_train.py,c10_model.py,c10_submit.sh} "$dst/"

if [[ $# == 2 ]]; then
    cp "$src/c10_train.slurm" "$dst/"
else
    (cd "$3" && shasum -a 256 --check --quiet hashes.txt)
    for f in C10_LOCK.md c10_train.py c10_model.py solver.py;do cmp "$dst/$f" "$3/$f";done
    cp "$3/hashes.txt" "$dst/fit.txt"
    cp "$src"/{c10_score.py,c10_stats.py,c10_roll.py,c10_live.py,c10_diagnostic.py,width_grade.py,c10_score.slurm} "$dst/"
fi
(
    cd "$dst"
    for script in *.sh *.slurm; do bash -n "$script"; done
    shasum -a 256 *.md inputs.txt training.txt *.py scorelib/*.py *.sh *.slurm > hashes.txt
    if [[ -f fit.txt ]];then shasum -a 256 fit.txt >> hashes.txt;fi
    shasum -a 256 --check --quiet hashes.txt
)
