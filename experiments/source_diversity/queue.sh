#!/usr/bin/env bash
# One foreground issuer only. Count all running and pending user jobs before sbatch.
set -euo pipefail
umask 077
export ROOT=$PWD
[[ $# == 2 && $1 =~ ^[a-z0-9]+$ && $2 == 150 ]]
tag=$1
export DEST="$ROOT/src/$tag"
test -r "$PH_SIF"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd data && sha256sum --quiet -c source.sha256)
sha256sum --quiet -c readers.sha256
for f in data/{dev.csv,test.csv,maze.pth} data/{9643692,9648455}/ema_12000.pt; do
    test -s "$f"
done
if test -f src/requests.txt && grep -Fq " $tag 150 evaluate" src/requests.txt; then
    echo "already issued" >&2
    exit 3
fi
active=$(squeue --me --all -r -h)
if (( $(printf '%s\n' "$active" | grep -c . || :) >= 5 )); then echo "no slot" >&2; exit 4; fi
id=$(sbatch --parsable --time=150 --job-name=ph-diverse --chdir="$DEST" \
    --output="$ROOT/jobs/%j.log" "$DEST/diverse.slurm")
echo "$id" | cut -d ';' -f 1 | awk -v t="$tag" '{print $1,t,150,"evaluate"}' | tee -a src/requests.txt
