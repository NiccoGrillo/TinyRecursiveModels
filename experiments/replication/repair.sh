#!/usr/bin/env bash
# Run only from the isolated evaluation root. One foreground submission at a time.
set -euo pipefail
umask 077
export ROOT=$PWD
tag=$1
shift
[[ $tag =~ ^[a-z0-9]+$ && $# == 3 && $1 =~ ^(17|53)$ ]]
export DEST="$ROOT/src/$tag"
test -r "$PH_SIF"
test -s data/test.csv
test ! -f data/train.csv
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd data && sha256sum --quiet -c source.sha256)
mkdir -p "jobs/$1"
sha256sum --quiet -c readers.sha256
for j in "$2" "$3"; do
    [[ $j =~ ^[0-9]+$ && $(sacct -nX -P -j "$j" -o State) == COMPLETED ]]
    src="$TRAIN_ROOT/jobs/$j"
    dst="jobs/$1/$j"
    test -s "$src/done.json"
    if test ! -d "$dst"; then
        mkdir "$dst"
        cp "$src"/{config.json,done.json,ema_8000.pt} "$dst"/
    fi
    for f in config.json done.json ema_8000.pt; do cmp -s "$src/$f" "$dst/$f"; done
done
if test -f src/requests.txt && grep -Fq " $tag 360 evaluate $*" src/requests.txt; then exit 3; fi
jobs=$(squeue --me --all -r -h)
if (( $(printf '%s\n' "$jobs" | grep -c . || :) >= 5 )); then echo "no slot" >&2; exit 4; fi
id=$(sbatch --parsable --time=360 --mem=72G --job-name="ph-repair-$1" --chdir="$DEST" \
      --output="$ROOT/jobs/%j.log" "$DEST/evaluate.slurm" "$@")
echo "${id%%;*} $tag 360 evaluate $*" | tee -a src/requests.txt
