#!/usr/bin/env bash
# Run from the private grid directory, using the same single issuer as queue.sh.
set -euo pipefail
umask 077
tag=$1
[[ $tag =~ ^grid[0-9]+$ ]]
export ROOT=$PWD DEST="$PWD/src/$tag"
test -r "$PH_SIF"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd data && sha256sum --quiet -c source.sha256)
if test -f src/requests.txt && grep -Fq " $tag " src/requests.txt; then exit 3; fi
jobs=$(squeue --me --all -r -h)
if (( $(printf '%s\n' "$jobs" | grep -c . || :) >= 5 )); then echo "no slot" >&2; exit 4; fi
id=$(sbatch --parsable --time=120 --mem=72G --job-name=ph-grid --chdir="$DEST" \
      --output="$ROOT/jobs/%j.log" "$DEST/grid.slurm")
echo "${id%%;*} $tag 120 grid" | tee -a src/requests.txt
