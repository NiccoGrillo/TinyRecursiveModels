#!/usr/bin/env bash
# From the repository root with immutable input bundle and a new destination.
set -euo pipefail
umask 077
[[ $# == 2 || $# == 3 ]]
src=experiments/normalized
dst=$2
bash "$src/mix_stage.sh" "$1" "$dst" "$src/MIX_LOCK.md"
cp "$src"/{C9_LOCK.md,c9_train.py,c8_energy.py,c9_submit.sh} "$dst/"
grep '  c8_energy.py$' "$src/evidence/c8fit1.sha256" | (cd "$dst" && shasum -a 256 -c --quiet)
if [[ $# == 2 ]]; then
    cp "$src/c9_train.slurm" "$dst/"
else
    (cd "$3" && shasum -a 256 --check --quiet hashes.txt)
    for f in C9_LOCK.md c9_train.py c8_energy.py solver.py;do cmp "$dst/$f" "$3/$f";done
    cp "$3/hashes.txt" "$dst/fit.txt"
    cp "$src"/{c9_score.py,c9_stats.py,c9_live.py,c9_diagnostic.py,c8_live.py,width_grade.py,c9_score.slurm} "$dst/"
fi
(
    cd "$dst"
    for script in *.sh *.slurm; do bash -n "$script"; done
    shasum -a 256 *.md inputs.txt training.txt *.py scorelib/*.py *.sh *.slurm > hashes.txt
    if [[ -f fit.txt ]];then shasum -a 256 fit.txt >> hashes.txt;fi
    shasum -a 256 --check --quiet hashes.txt
)
