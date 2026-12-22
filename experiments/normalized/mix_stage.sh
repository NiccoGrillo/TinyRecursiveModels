#!/usr/bin/env bash
# From the repository root. Arguments are a local q1 bundle, a new destination,
# and optionally the predeclared study protocol to freeze with the scripts.
set -euo pipefail
umask 077
[[ $# == 2 || $# == 3 ]]
q1=$1
dest=$2
src=experiments/normalized
cmp "$q1/hashes.txt" "$src/evidence/q1.sha256"
(cd "$q1" && shasum -a 256 --check --quiet hashes.txt)
mkdir "$dest"
mkdir "$dest/scorelib"
# Copy only the authenticated q1 source files.
while read -r sha name; do
    cp "$q1/$name" "$dest/$name"
done < "$src/evidence/q1.sha256"
cp "$src"/{mix_roll.py,mix_eval.py,mix_eval.slurm} "$dest/"
if [[ $# == 3 ]]; then cp "$3" "$dest/MIX_LOCK.md"; fi
(
    cd "$dest"
    bash -n mix_eval.slurm
    shasum -a 256 *.md inputs.txt training.txt *.py scorelib/*.py *.sh *.slurm > hashes.txt
    shasum -a 256 --check --quiet hashes.txt
)
