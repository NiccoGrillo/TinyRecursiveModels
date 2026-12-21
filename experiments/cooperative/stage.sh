#!/usr/bin/env bash
# Local packaging only. From the repository root, pass an unused private directory
# and the earlier generated training-data validation receipt.
set -euo pipefail
umask 077
stage=$1
validation=$2
[[ $(shasum -a 256 "$validation" | cut -d' ' -f1) == 6b33209850ff689744eb089c987fb87a6c08c40d634758ab6a6e5ec7b13cdcb9 ]]
mkdir "$stage"
cp "$validation" "$stage/validation.json"
for source in alternative_descent/backbone conditional_paths/{branches,feedback,proposal} \
    answer_archive/{budget,reader} history_control/history prefix_memory/io_utils \
    paired_generation/{pg,pg_cache,pg_model,pg_rollout} recovery_generator/{prior,recovery} \
    reader_challenge/challengers cooperative/{credit,controller,rollout,c3train}; do
    cp "experiments/$source.py" "$stage/"
done
cp experiments/cooperative/{LOCK.md,run.slurm,submit.sh} "$stage/"
(
    cd "$stage"
    bash -n run.slurm
    bash -n submit.sh
    shasum -a 256 *.py validation.json LOCK.md run.slurm submit.sh > hashes.txt
    shasum -a 256 --check --quiet hashes.txt
)
