#!/usr/bin/env bash
# One foreground issuer. Do not retry under the same experiment tag.
set -euo pipefail
umask 077
export ROOT=$PWD
tag=$1
seed=$2
[[ $tag =~ ^[a-z0-9]+$ && $seed =~ ^(17|53)$ && $# == 2 ]]
export DEST="$ROOT/src/$tag"
test -r "$PH_SIF"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd data && sha256sum --quiet -c source.sha256)
sha256sum --quiet -c readers.sha256
if test -f src/requests.txt && grep -Fq " $tag 240 score $seed" src/requests.txt; then exit 3; fi
active=$(squeue --me --all -r -h)
if (( $(printf '%s\n' "$active" | grep -c . || :) >= 5 )); then echo "no slot" >&2; exit 4; fi
id=$(sbatch --parsable --time=240 --job-name="ph-front-$seed" --chdir="$DEST" \
      --output="$ROOT/jobs/%j.log" "$DEST/run.slurm" "$seed")
echo "${id%%;*} $tag 240 score $seed" | tee -a src/requests.txt
