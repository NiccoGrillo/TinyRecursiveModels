#!/usr/bin/env bash
# From the private C6 root. Arguments are stage full private ungated shard count split manifest_sha.
set -euo pipefail
umask 077
[[ $# == 8 && "$1" =~ ^v[1-9][0-9]*$ ]]
tag=$1
export ROOT=$PWD DEST="$PWD/src/$tag" FULL=$2 PRIVATE=$3 UNGATED=$4 SHARD=$5 SHARDS=$6
export PG="$(dirname "$ROOT")/ph-pairs-54b78e0"
export REV="$(dirname "$ROOT")/ph-revision-72492d7"
export TRAIN="$(dirname "$ROOT")/ph-cooperative-eb29c90-v1"
export SPLIT=$7 FRESH=$8
[[ "$SPLIT" =~ ^(dev|confirm)$ && "$FRESH" =~ ^[0-9a-f]{64}$ ]]
export CASES="$ROOT/inputs/$SPLIT"
if [[ "$SPLIT" == dev ]]; then [[ "$SHARDS" == 2 ]]; else [[ "$SHARDS" == 4 ]]; fi
[[ "$SHARD" =~ ^[0-9]+$ && "$SHARDS" =~ ^[1-9][0-9]*$ && $SHARD -lt $SHARDS && $SHARDS -le 8 ]]
test -r "$PH_SIF"
test ! -e "$CASES/test.csv"
(cd "$CASES" && echo "$FRESH  fresh.json
$(python3 -c 'import json;print(json.load(open("fresh.json"))["questions_sha256"])')  questions.bin" | sha256sum --quiet -c -)
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
parents=""
check() {
    [[ "$2" =~ ^[0-9]+$ ]]
    local fit
    fit=$(awk -v id="$2" -v arm="$1" '$1==id && $3==arm{print $2}' src/requests.txt)
    [[ "$fit" =~ ^t[1-9][0-9]*$ ]]
    cmp "src/$fit/C6_LOCK.md" "$DEST/C6_LOCK.md"
    for file in src/"$fit"/*.py;do cmp "$file" "$DEST/${file##*/}";done
    case "$(sacct -nX -P -j "$2" -o State)" in
        COMPLETED) test -s "jobs/$2/receipts.sha256" ;;
        RUNNING|PENDING|COMPLETING) parents="$parents:$2" ;;
        *) exit 2 ;;
    esac
}
check full "$FULL"
check private "$PRIVATE"
check ungated "$UNGATED"
args=()
if [[ -n "$parents" ]];then args+=(--dependency="afterok$parents" --kill-on-invalid-dep=yes);fi
exec 8>>"$TRAIN/src/submit.lock"
flock -x 8
active=$(squeue --me --all -r -h -o '%i')
num=$(printf '%s\n' "$active" | awk 'NF{n++} END{print n+0}')
if (( num>=5 )); then echo "all five slots occupied" >&2; exit 4; fi
if grep -Fq " $tag $SPLIT$SHARD " src/requests.txt;then exit 3;fi
while read -r job t arm rest;do
    if [[ "$arm" == "$SPLIT$SHARD" ]] && grep -Fxq "$job" <<<"$active";then exit 5;fi
done <src/requests.txt
id=$(sbatch --parsable "${args[@]}" --job-name="ph-c6-$SPLIT$SHARD" --chdir="$DEST" \
    --output="$ROOT/jobs/%j.log" "$DEST/run.slurm")
echo "${id%%;*} $tag $SPLIT$SHARD $FULL:$PRIVATE:$UNGATED $SHARDS 540" | tee -a src/requests.txt
