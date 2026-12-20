#!/usr/bin/env bash
# Single foreground issuer. Training lives beside the earlier bank, scoring in its own root.
set -euo pipefail
umask 077
export ROOT=$PWD
tag=$1
shift
[[ $tag =~ ^[a-z0-9]+$ ]]
export DEST="$ROOT/src/$tag"
test -r "$PH_SIF"
test -s "$DEST/long.slurm"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd data && sha256sum --quiet -c source.sha256)
case "$*" in
  train)
    test ! -f data/test.csv
    test -s jobs/9673365/summary.json
    [[ $(sacct -nX -P -j 9673365 -o State) == COMPLETED ]]
    ;;
  "score "*)
    [[ $# == 4 && $2 =~ ^[0-9]+$ && $3 =~ ^(17|53)$ && $4 =~ ^(first|last)$ ]]
    test -s data/test.csv
    test -s "readers/$2/done.json"
    [[ $(sacct -nX -P -j "$2" -o State) == COMPLETED ]]
    sha256sum --quiet -c readers.sha256
    ;;
  *) exit 2 ;;
esac
ledger=src/history.txt
if test -f "$ledger" && grep -Fq " $tag 150 $*" "$ledger"; then
    echo "already issued" >&2
    exit 3
fi
jobs=$(squeue --me --all -r -h)
if (( $(printf '%s\n' "$jobs" | grep -c . || :) >= 5 )); then
    echo "no slot" >&2
    exit 4
fi
name="$*"
name=${name// /-}
id=$(sbatch --parsable --time=150 --mem=56G --job-name="ph-history-$name" --chdir="$DEST" \
      --output="$ROOT/jobs/%j.log" "$DEST/long.slurm" "$@")
echo "${id%%;*} $tag 150 $*" | tee -a "$ledger"
