#!/usr/bin/env bash
# From repository root. Supply the immutable q1 bundle and a new target.
set -euo pipefail
umask 077
[[ $# == 2 || $# == 3 ]]
src=experiments/normalized
dst=$2
bash "$src/mix_stage.sh" "$1" "$dst" "$src/MIX_LOCK.md"
cp "$src"/{C8_LOCK.md,c8_train.py,c8_pairs.py,c8_energy.py,c8_objective.py,c8_submit.sh} "$dst/"
if [[ $# == 2 ]]; then
    cp "$src"/c8_train.slurm "$dst/"
else
    (cd "$3" && shasum -a 256 --check --quiet hashes.txt)
    for f in C8_LOCK.md c8_energy.py c8_train.py c8_pairs.py c8_objective.py;do cmp "$dst/$f" "$3/$f";done
    cp "$3/hashes.txt" "$dst/fit.txt"
    cp "$src"/{c8_score.py,c8_stats.py,c8_live.py,width_grade.py,c8_score.slurm} "$dst/"
fi
(
    cd "$dst"
    for script in *.sh *.slurm; do bash -n "$script"; done
    shasum -a 256 *.md inputs.txt training.txt *.py scorelib/*.py *.sh *.slurm > hashes.txt
    if [[ -f fit.txt ]];then shasum -a 256 fit.txt >> hashes.txt;fi
    shasum -a 256 --check --quiet hashes.txt
)
