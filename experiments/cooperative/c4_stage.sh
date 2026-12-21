#!/usr/bin/env bash
# From the repository root. Reuse the unchanged C3 numerical dependencies.
set -euo pipefail
umask 077
src=experiments/cooperative
stage=$1
bash "$src/stage.sh" "$stage" experiments/conditional_paths/evidence/validation.json
(cd "$stage" && shasum -a 256 --check --quiet hashes.txt)
cmp "$stage/hashes.txt" "$src/evidence/c1.sha256"
cp "$src"/{c4_train,c4_learn,c4_model,c4_roll,c4_panel,c4_analysis,c3_probe,joint_credit,utility}.py "$stage/"
cp "$src/c4.slurm" "$stage/run.slurm"
cp "$src/c4_submit.sh" "$stage/submit.sh"
cp "$src/C4_LOCK.md" "$stage/LOCK.md"
(
    cd "$stage"
    bash -n run.slurm
    bash -n submit.sh
    shasum -a 256 *.py validation.json LOCK.md run.slurm submit.sh > hashes.txt
    shasum -a 256 --check --quiet hashes.txt
)
