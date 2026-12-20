#!/usr/bin/env bash
# Run once from the separate paired evaluation root with one foreground issuer.
# tag fit17 fit53 first17 last17 first53 last53 wide
set -euo pipefail
umask 077
export ROOT=$PWD
tag=$1
shift
[[ $tag =~ ^[a-z0-9]+$ && $# == 7 ]]
export DEST="$ROOT/src/$tag"
test -r "$PH_SIF"
test -s "$DEST/score.slurm"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd data && sha256sum --quiet -c source.sha256)
sha256sum --quiet -c readers.sha256
test -s data/test.csv
for id in "$@"; do
    [[ $id =~ ^[0-9]+$ ]]
    [[ $(sacct -nX -P -j "$id" -o State) == COMPLETED ]]
done
for id in "$1" "$2"; do test -s "readers/$id/done.json"; done
for id in "$3" "$4" "$5" "$6" "$7"; do test -s "jobs/$id/predict.json"; done
ledger=src/reader_jobs.txt
if test -f "$ledger" && awk -v t="$tag" '$2==t{found=1} END{exit !found}' "$ledger"; then
    echo "already issued" >&2
    exit 3
fi
jobs=$(squeue --me --all -r -h)
if (( $(printf '%s\n' "$jobs" | grep -c . || :) >= 5 )); then
    echo "no slot" >&2
    exit 4
fi
id=$(sbatch --parsable --time=90 --mem=56G --chdir="$DEST" --output="$ROOT/jobs/%j.log" \
     "$DEST/score.slurm" "$@")
echo "${id%%;*} $tag 90 $*" | tee -a "$ledger"
