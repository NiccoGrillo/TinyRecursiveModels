#!/usr/bin/env bash
# From the repository root. Supply the immutable q1 and fold1 and a new destination.
# Optional fourth argument is the matching C11 training bundle for evaluation.
set -euo pipefail
umask 077
[[ $# == 3 || $# == 4 ]]
src=experiments/normalized
dst=$3
cmp "$2/hashes.txt" "$src/evidence/fold1.sha256"
(cd "$2" && shasum -a 256 --check --quiet hashes.txt)
bash "$src/mix_stage.sh" "$1" "$dst" "$src/MIX_LOCK.md"
cp "$2/solver.py" "$dst/fold_driver.py"
cp "$src"/{C11_LOCK.md,c11_model.py,c11_loss.py,c11_train.py,c11_submit.sh} "$dst/"
cp "$src"/{roles_train.py,roles_live.py,roles_model.py,folds.py,evidence/fold1.sha256} "$dst/"
if [[ $# == 3 ]];then
    cp "$src/c11_train.slurm" "$dst/"
else
    (cd "$4" && shasum -a 256 --check --quiet hashes.txt)
    for f in "$dst"/*.py "$dst"/C11_LOCK.md "$dst"/c11_submit.sh;do cmp "$f" "$4/${f##*/}";done
    cp "$4/hashes.txt" "$dst/fit.txt"
    cp "$src"/{c10_live.py,c10_model.py,c10_roll.py,c10_stats.py,width_grade.py} "$dst/"
    cp "$src"/{c11_live.py,c11_stats.py,c11_score.py,c11_score.slurm} "$dst/"
fi
(
    cd "$dst"
    for script in *.sh *.slurm;do bash -n "$script";done
    shasum -a 256 *.md inputs.txt training.txt *.py scorelib/*.py *.sh *.slurm fold1.sha256 > hashes.txt
    if [[ -f fit.txt ]];then shasum -a 256 fit.txt >> hashes.txt;fi
    shasum -a 256 --check --quiet hashes.txt
)
