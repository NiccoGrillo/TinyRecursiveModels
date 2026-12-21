#!/usr/bin/env bash
# Package the unchanged C4 numerical environment plus the specified new phase.
set -euo pipefail
stage=$1
tag=$2
src=experiments/cooperative
[[ "$tag" =~ ^[hfj][1-9][0-9]*$ ]]
bash "$src/c4_stage.sh" "$stage"
cmp "$stage/hashes.txt" "$src/evidence/w1.sha256"
cp "$src/c5_bank.py" "$stage/"
if [[ "$tag" != h* ]];then
    cp "$src"/c5_{model,roll,train,objective}.py "$stage/"
fi
if [[ "$tag" == j* ]];then
    cp "$src"/c5_evaluate.py "$stage/"
fi
cp "$src/C5_LOCK.md" "$stage/LOCK.md"
cp "$src/c5.slurm" "$stage/run.slurm"
case "$tag" in
    h*) cp "$src/c5_submit.sh" "$stage/submit.sh";;
    f*) cp "$src/c5_submit_fit.sh" "$stage/submit.sh";;
    j*) cp "$src/c5_submit_eval.sh" "$stage/submit.sh"
        cp "$src/c5_eval.slurm" "$stage/run.slurm";;
esac
(
    cd "$stage"
    bash -n run.slurm
    bash -n submit.sh
    shasum -a 256 *.py validation.json LOCK.md run.slurm submit.sh > hashes.txt
    shasum -a 256 --check --quiet hashes.txt
)
