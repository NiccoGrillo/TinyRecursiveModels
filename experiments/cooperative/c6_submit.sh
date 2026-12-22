#!/usr/bin/env bash
set -euo pipefail
umask 077
tag=$1
arm=$2
export ROOT=$PWD DEST="$PWD/src/$tag" PH_ARM="$arm"
export PG="$(dirname "$ROOT")/ph-pairs-54b78e0"
export REV="$(dirname "$ROOT")/ph-revision-72492d7"
export TRAIN="$(dirname "$ROOT")/ph-cooperative-eb29c90-v1"
test -r "$PH_SIF"
test ! -e "$PG/data/test.csv"
test -r "$PG/jobs/9702898/done.json"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd "$TRAIN/jobs/17" && echo '111b6821937fffa22cb1c74cf0b09f27636bc7f7c74cedf779494751bdffb822  9781438/ema_6000.pt'|sha256sum --quiet -c -)
parent=none
export PRIOR=none
[[ "$tag" =~ ^m[1-9][0-9]*$ && "$arm" =~ ^mine[0-3]$ && $# -le 3 ]]
export PH_SHARD=${arm#mine}
limit=360
if [[ $# = 3 ]];then
    parent=$3
    [[ "$parent" =~ ^[0-9]+$ ]]
    export PRIOR="$ROOT/jobs/$parent"
    cmp "$PRIOR/code.txt" "$DEST/hashes.txt"
    test -s "$PRIOR/progress.json"
    test ! -f "$PRIOR/done.json"
    grep -Fq "$parent $tag $arm " src/requests.txt
    [[ $(sacct -nX -P -j "$parent" -o State) =~ ^(FAILED|TIMEOUT|PREEMPTED|NODE_FAIL|CANCELLED) ]]
fi
exec 8>>"$TRAIN/src/submit.lock"
flock -x 8
active=$(squeue --me --all -r -h -o '%i')
num=$(printf '%s\n' "$active" | awk 'NF{n++} END{print n+0}')
if (( num>=5 )); then echo "all five slots occupied" >&2; exit 4; fi
if [[ -f src/requests.txt ]];then
    if grep -Fq " $tag $arm $parent " src/requests.txt;then exit 3;fi
    while read -r job registered method rest;do
        if [[ "$method" == "$arm" ]] && grep -Fxq "$job" <<<"$active";then exit 5;fi
    done < src/requests.txt
fi
id=$(sbatch --parsable --time="$limit" --job-name="ph-c6-$arm" --chdir="$DEST" --output="$ROOT/jobs/%j.log" "$DEST/run.slurm")
echo "${id%%;*} $tag $arm $parent none $limit" | tee -a src/requests.txt
