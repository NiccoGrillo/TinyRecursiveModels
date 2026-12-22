#!/usr/bin/env bash
set -euo pipefail
umask 077
stage=$1
tag=$2
src=experiments/cooperative
[[ "$tag" =~ ^[mptv][1-9][0-9]*$ ]]
bash "$src/c5_stage.sh" "$stage" j2
cmp "$stage/hashes.txt" "$src/evidence/j2.sha256"
cp "$src"/{C6_MINE.md,c6_pool.py,c6_mine.py,c6_generate.sh} experiments/maze_transfer/generate.cpp "$stage/"
if [[ "$tag" == m* ]];then
    cp "$src/c6_submit.sh" "$stage/submit.sh"
    cp "$src/c6_mine.slurm" "$stage/run.slurm"
else
    cp "$src"/{C6_LOCK.md,c6_model.py,c6_objective.py,c6_bank.py,c6_train.py} "$stage/"
    case "$tag" in
        p2) cp "$src"/{c6_evaluate.py,c6_replay.py} "$stage/"; kind=replay ;;
        p*) cp "$src/c6_check.py" "$stage/"; kind=check ;;
        t*) kind=fit ;;
        v*) cp "$src/c6_evaluate.py" "$stage/"; kind=eval ;;
    esac
    submit=$kind
    if [[ "$kind" == replay ]]; then submit=check; fi
    cp "$src/c6_submit_${submit}.sh" "$stage/submit.sh"
    cp "$src/c6_${kind}.slurm" "$stage/run.slurm"
fi
(
    cd "$stage"
    for file in *.sh run.slurm; do bash -n "$file"; done
    shasum -a 256 *.py *.md generate.cpp validation.json run.slurm *.sh > hashes.txt
    shasum -a 256 --check --quiet hashes.txt
)
