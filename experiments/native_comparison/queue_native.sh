#!/usr/bin/env bash
# One foreground issuer only. Count all running and pending user jobs before sbatch.
set -euo pipefail
umask 077
export ROOT=$PWD
[[ $# == 2 && $1 =~ ^[a-z0-9]+$ && $2 == 240 ]]
tag=$1
export DEST="$ROOT/src/$tag"
test -r "$PH_SIF"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd data && sha256sum --quiet -c source.sha256)
sha256sum --quiet -c readers.sha256
for f in data/{dev.csv,test.csv,maze.pth} jobs/9707276/{17,53}/9707276/{private.npz,selections.npz,groups.npz,score.json}; do
    test -s "$f"
done
if test -f src/requests.txt && grep -Fq " $tag 240 native" src/requests.txt; then
    echo "already issued" >&2
    exit 3
fi
active=$(squeue --me --all -r -h)
if (( $(printf '%s\n' "$active" | grep -c . || :) >= 5 )); then echo "no slot" >&2; exit 4; fi
id=$(sbatch --parsable --time=240 --job-name=ph-native --chdir="$DEST" \
    --output="$ROOT/jobs/%j.log" "$DEST/native.slurm")
echo "$id" | cut -d ';' -f 1 | awk -v t="$tag" '{print $1,t,240,"native"}' | tee -a src/requests.txt
