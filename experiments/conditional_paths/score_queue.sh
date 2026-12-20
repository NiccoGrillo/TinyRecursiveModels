#!/usr/bin/env bash
# One foreground issuer only, running from the evaluation root.
set -euo pipefail
umask 077
: "${PH_SIF:?missing image}"
export ROOT=$PWD
tag=$1
minutes=$2
shift 2
[[ $tag =~ ^[a-z0-9]+$ && $minutes =~ ^[1-9][0-9]{0,2}$ ]] && (( minutes <= 540 )) || exit 2
export DEST="$ROOT/src/$tag"
test -r "$PH_SIF"
test -s "$DEST/score.slurm"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd data && sha256sum --quiet -c source.sha256)
case "$*" in
    "smoke both") test ! -f data/test.csv ;;
    "wide both"|"first 17"|"first 53"|"last 17"|"last 53")
        smoke=$(awk -v tag="$tag" '$2==tag && $4=="smoke"{print $1}' src/jobs.txt)
        [[ $smoke =~ ^[0-9]+$ ]]
        test -s "jobs/$smoke/predict.json"
        [[ $(sacct -nX -P -j "$smoke" -o State) == COMPLETED ]]
        test -s data/test.csv
        sha256sum --quiet -c fits.sha256
        ;;
    *) exit 2 ;;
esac
if test -f src/jobs.txt && awk -v tag="$tag" -v part="$1" -v s="$2" \
    '$2==tag && $4==part && $5==s{found=1} END{exit !found}' src/jobs.txt; then
    echo "already issued" >&2
    exit 3
fi
jobs=$(squeue --me --all -r -h)
if (( $(printf '%s\n' "$jobs" | grep -c . || :) >= 5 )); then
    echo "no slot" >&2
    exit 4
fi
id=$(sbatch --parsable --time="$minutes" --job-name="ph-outcome-$1-$2" --mem=56G \
    --chdir="$DEST" --output="$ROOT/jobs/%j.log" "$DEST/score.slurm" "$@")
echo "${id%%;*} $tag $minutes $*" | tee -a "$ROOT/src/jobs.txt"
