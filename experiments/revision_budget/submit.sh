#!/usr/bin/env bash
# Single foreground issuer in a separate training directory. No test inputs.
set -euo pipefail
umask 077
export ROOT=$PWD
[[ $# == 4 && $1 == budget1 && $2 == both ]]
[[ ($3 == 17 && $4 == 9702898) || ($3 == 53 && $4 == 9702899) ]]
export DEST="$ROOT/src/$1"
test -r "$PH_SIF"
test -d "$ROOT/jobs"
test ! -e "$PG/data/test.csv"
test ! -e "$ROOT/data/test.csv"
test -s "$PG/jobs/9702898/done.json"
test -s "$PG/jobs/9702899/done.json"
test -s "readers/${3}_no_energy_9600.pt"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd "$PG/data" && sha256sum --quiet -c source.sha256)
sha256sum --quiet -c readers.sha256
if test -f src/requests.txt && grep -Fq " budget1 60 both $3 " src/requests.txt; then exit 3; fi
active=$(squeue --me --all -r -h)
if (( $(printf '%s\n' "$active" | grep -c . || :) >= 5 )); then echo "no slot" >&2; exit 4; fi
id=$(sbatch --parsable --time=60 --job-name="ph-budget1-both-$3" --chdir="$DEST" \
      --output="$ROOT/jobs/%j.log" "$DEST/run.slurm" "$3" "$4")
echo "${id%%;*} budget1 60 both $3 $4" | tee -a src/requests.txt
