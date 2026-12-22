#!/usr/bin/env bash
# From repository root. Optional third argument is a verified W1 fit bundle.
set -euo pipefail
umask 077
[[ $# == 2 || $# == 3 ]]
src=experiments/normalized
dst=$2
bash "$src/mix_stage.sh" "$1" "$dst" "$src/MIX_LOCK.md"
cp "$src"/{WIDTH_LOCK.md,width_bank.py,width_roll.py,width_submit.sh} "$dst/"
if [[ $# == 2 ]]; then
    cp "$src"/{selector_data.py,train_selector.py,width_train.py,width_fit.slurm} "$dst/"
else
    (cd "$3" && shasum -a 256 --check --quiet hashes.txt)
    for f in WIDTH_LOCK.md width_roll.py width_bank.py; do cmp "$dst/$f" "$3/$f"; done
    cp "$3/hashes.txt" "$dst/fit.txt"
    cp "$src"/{width_score.py,width_grade.py,width_stats.py,width_time.py,width_score.slurm} "$dst/"
fi
(
    cd "$dst"
    for script in *.sh *.slurm; do bash -n "$script"; done
    shasum -a 256 *.md inputs.txt training.txt *.py scorelib/*.py *.sh *.slurm > hashes.txt
    if [[ -f fit.txt ]];then shasum -a 256 fit.txt >> hashes.txt;fi
    shasum -a 256 --check --quiet hashes.txt
)
