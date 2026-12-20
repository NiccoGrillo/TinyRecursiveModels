#!/usr/bin/env bash
# One foreground issuer only. Count all jobs owned by this user across the cluster.
set -euo pipefail
umask 077
export ROOT=$PWD
[[ $# == 1 ]]
tag=$1
minutes=480
seed=both
[[ $tag =~ ^[a-z0-9]+$ && $minutes =~ ^[1-9][0-9]*$ && $minutes -le 540 ]]
export DEST="$ROOT/src/$tag"
test -r "$PH_SIF"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd data && sha256sum --quiet -c source.sha256)
sha256sum --quiet -c readers.sha256
sha256sum --quiet -c bank.sha256
(cd src/dualvalue && sha256sum --quiet -c hashes.txt)
for f in bank/9673365/{summary.json,train_{17,53}.npz,dev_{17,53}.npz} data/{dev,test}.csv \
         "$DEST"/{value.py,value.json,VALUE.md,value.slurm,priority.py,rollout.py}; do test -s "$f"; done
if test -f src/value_requests.txt && grep -Fq " $tag $minutes value $seed" src/value_requests.txt; then
    echo "already issued" >&2
    exit 3
fi
jobs=$(squeue --me --all -r -h)
if (( $(printf '%s\n' "$jobs" | grep -c . || :) >= 5 )); then echo "no slot" >&2; exit 4; fi
id=$(sbatch --parsable --time="$minutes" --mem=72G --job-name="ph-value-$seed" --chdir="$DEST" \
      --output="$ROOT/jobs/%j.log" "$ROOT/src/dualvalue/dualvalue.slurm")
echo "$id" | cut -d ';' -f 1 | awk -v t="$tag" -v m="$minutes" -v s="$seed" '{print $1,t,m,"value",s}' | tee -a src/value_requests.txt
