#!/usr/bin/env bash
# From the standardized study root.
set -euo pipefail
umask 077
tag=$1
[[ $# == 1 && "$tag" =~ ^mix[0-9]+$ ]]
export ROOT=$PWD DEST="$PWD/mix/src/$tag" FIT="$PWD/selector/jobs/9787808"
export DIGEST=ab084d1d4687de16556232b5719e874f31944c3ef1a2218c75ded3f0d175eee2
test -r "$PH_SIF"
exec 8>>selector/src/submit.lock
flock -x 8
mkdir -p mix/jobs
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
echo "$DIGEST  $FIT/aggregate.json"|sha256sum --quiet -c -
if grep -Fq " $tag mix " c7/requests.txt;then exit 3;fi
active=$(squeue --me --all -r -h -o '%i')
num=$(printf '%s\n' "$active" | awk 'NF{n++}END{print n+0}')
if ((num>=5));then exit 4;fi
id=$(sbatch --parsable --time=120 --job-name=ph-c7-mix --chdir="$DEST" \
    --output="$ROOT/mix/jobs/%j.log" "$DEST/mix_eval.slurm")
echo "${id%%;*} $tag mix 9787808 120" | tee -a c7/requests.txt
