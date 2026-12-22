#!/usr/bin/env bash
# Called from the normalized root. All C7 sbatch calls share a lock here.
set -euo pipefail
umask 077
[[ $# == 2 && "$1" =~ ^fold[1-9][0-9]*$ && "$2" =~ ^fold[0-3]$ ]]
tag=$1
arm=$2
seeds=(701 709 719 727)
export ROOT="$PWD/c7" DEST="$PWD/c7/src/$tag" SEED=${seeds[${arm:4:1}]} PRIOR=none
test -r "$PH_SIF"
exec 8>>selector/src/submit.lock
flock -x 8
mkdir -p "$ROOT/jobs"
test ! -e "$ROOT/data/test.csv"
test ! -e "$ROOT/data/test"
(cd "$ROOT/data" && sha256sum --quiet -c source.sha256)
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cmp "$DEST/inputs.txt" "$ROOT/data/source.sha256"
touch "$ROOT/requests.txt"
if grep -Fq " $tag $arm " "$ROOT/requests.txt"; then exit 3;fi
active=$(squeue --me --all -r -h -o '%i')
num=$(printf '%s\n' "$active" | awk 'NF{n++}END{print n+0}')
if ((num>=5));then exit 4;fi
id=$(sbatch --parsable --time=540 --job-name="ph-c7-$arm" --chdir="$DEST" \
    --output="$ROOT/jobs/%j.log" "$DEST/train.slurm")
echo "${id%%;*} $tag $arm $SEED 540" | tee -a "$ROOT/requests.txt"
