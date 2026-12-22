#!/usr/bin/env bash
# From the repository root. Supply the original q1, the fold1 bundle and two new destinations.
set -euo pipefail
umask 077
[[ $# == 4 && "$3" != "$4" ]]
src=experiments/normalized
cmp "$2/hashes.txt" "$src/evidence/fold1.sha256"
(cd "$2" && shasum -a 256 --check --quiet hashes.txt)
for dest in "$3" "$4"; do
    bash "$src/mix_stage.sh" "$1" "$dest" "$src/MIX_LOCK.md"
    cp "$src"/{C7_ROLES.md,roles_live.py,roles_model.py,roles_submit.sh} "$dest/"
    if [[ "$dest" == "$3" ]]; then
        cp "$2/solver.py" "$dest/fold_driver.py"
        cp "$src"/{C7_FOLDS.md,folds.py,roles_train.py,roles_train.slurm,evidence/fold1.sha256} "$dest/"
    else
        cp "$src"/{roles_score.py,roles_eval.py,roles_eval.slurm} "$dest/"
        cp "$3/hashes.txt" "$dest/roles.sha256"
    fi
    (
        cd "$dest"
        for script in *.slurm *.sh; do bash -n "$script"; done
        shasum -a 256 *.md inputs.txt training.txt *.py scorelib/*.py *.sh *.slurm *.sha256 > hashes.txt
        shasum -a 256 --check --quiet hashes.txt
    )
done
