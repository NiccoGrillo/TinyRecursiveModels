#!/usr/bin/env bash
# Run from the separate FPRM project root.
set -euo pipefail
umask 077
export ROOT=$PWD
tag=$1
minutes=$2
shift 2
[[ $tag =~ ^[a-z0-9]+$ && $minutes =~ ^[1-9][0-9]*$ && $minutes -le 540 ]]
export DEST="$ROOT/src/$tag"
test -r "$PH_SIF"
test -s "$FIT/done.json"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
if [[ $1 == preflight ]]; then
    [[ $# == 1 ]]
else
    [[ $# == 3 && $1 == evaluate && $2 =~ ^[0-9]+$ && $3 =~ ^[01]$ ]]
    [[ $(sacct -nX -P -j "$2" -o State) == COMPLETED ]]
    test -s "$ROOT/test/test.csv"
fi
if test -f src/requests.txt && grep -Fq " $tag $minutes $*" src/requests.txt; then exit 3; fi
active=$(squeue --me --all -r -h)
if (( $(printf '%s\n' "$active" | grep -c . || :) >= 5 )); then echo "no slot" >&2; exit 4; fi
id=$(sbatch --parsable --time="$minutes" --job-name="ph-family-$1" --chdir="$DEST" \
      --output="$ROOT/jobs/%j.log" "$DEST/run.slurm" "$@")
echo "${id%%;*} $tag $minutes $*" | tee -a src/requests.txt
