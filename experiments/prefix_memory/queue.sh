#!/usr/bin/env bash
# One foreground issuer only. Call on the login node in a private study root.
# Do not leave a second issuer submitting into the same allocation.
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
test -s "$DEST/run.slurm"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd data && sha256sum --quiet -c source.sha256)
case "$*" in
    audit) ;;
    "fit "*)
        [[ $# == 4 && $2 =~ ^(plain|private|exchange)$ && $3 =~ ^(17|53)$ && $4 =~ ^[0-9]+$ ]] || exit 2
        test -s "$ROOT/jobs/$4/audit.json"
        [[ $(sacct -nX -P -j "$4" -o State) == COMPLETED ]]
        test ! -f data/test.csv
        ;;
    "evaluate "*)
        [[ $# == 3 && $2 =~ ^[0-9]+$ && $3 =~ ^(full|self|cross)$ ]] || exit 2
        test -s "$ROOT/jobs/$2/done.json"
        test -s data/test.csv
        ;;
    *) exit 2;;
esac
# A duplicate is an error. Inspect any failed job before using a new package.
if test -f src/jobs.txt && grep -Fq " $tag $minutes $*" src/jobs.txt; then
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
id=$(sbatch --parsable --time="$minutes" --job-name="ph-width-${name:0:22}" --mem=56G \
    --chdir="$DEST" --output="$ROOT/jobs/%j.log" "$DEST/run.slurm" "$@")
echo "${id%%;*} $tag $minutes $*" | tee -a "$ROOT/src/jobs.txt"
