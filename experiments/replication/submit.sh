#!/usr/bin/env bash
# Single foreground issuer. Count every submitted job before any new allocation.
set -euo pipefail
umask 077
export ROOT=$PWD
tag=$1
minutes=$2
shift 2
[[ $tag =~ ^[a-z0-9]+$ && $minutes =~ ^[1-9][0-9]*$ && $minutes -le 540 ]]
export DEST="$ROOT/src/$tag"
test -r "$PH_SIF"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
case "$1" in
  both|sudoku|maze)
    [[ $# == 1 ]]
    if [[ $1 != sudoku ]]; then
      (cd training && sha256sum --quiet -c bank.sha256 && sha256sum --quiet -c readers.sha256)
      (cd scoring && sha256sum --quiet -c readers.sha256 && sha256sum --quiet -c source.sha256)
      test -s "$DEST/maze/PLAN.md"
    fi
    if [[ $1 != maze ]]; then
      (cd "$SUDOKU/data" && sha256sum --quiet -c source.sha256)
      test -s "$DEST/grid/experiments/branch_controls/PLAN.md"
    fi ;;
  audit|train)
    [[ $2 =~ ^(17|53)$ && $3 =~ ^[0-9]+$ ]]
    test ! -f "$PG/data/test.csv"
    test -s "$PG/jobs/$3/done.json"
    if [[ $1 == audit ]]; then [[ $# == 3 ]]
    else
      [[ $# == 5 && $4 =~ ^[0-9]+$ && $5 =~ ^(private|paired|single)$ ]]
      [[ $(sacct -nX -P -j "$4" -o State) == COMPLETED ]]
      test -s "$ROOT/jobs/$4/audit.json"
    fi ;;
  *) exit 2 ;;
esac
if test -f src/requests.txt && grep -Fq " $tag $minutes $*" src/requests.txt; then exit 3; fi
active=$(squeue --me --all -r -h)
if (( $(printf '%s\n' "$active" | grep -c . || :) >= 5 )); then echo "no slot" >&2; exit 4; fi
title="$*"
id=$(sbatch --parsable --time="$minutes" --job-name="ph-$tag-${title// /-}" --chdir="$DEST" \
       --output="$ROOT/jobs/%j.log" "$DEST/run.slurm" "$@")
echo "${id%%;*} $tag $minutes $*" | tee -a src/requests.txt
