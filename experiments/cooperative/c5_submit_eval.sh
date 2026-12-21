#!/usr/bin/env bash
# From the private C5 root. job arguments in order full private standard, then shard number and count.
set -euo pipefail
umask 077
[[ $# == 6 && "$1" =~ ^j[1-9][0-9]*$ ]]
tag=$1
export ROOT=$PWD DEST="$PWD/src/$tag" FULL=$2 PRIVATE=$3 STANDARD=$4 SHARD=$5 SHARDS=$6
export PG="$(dirname "$ROOT")/ph-pairs-54b78e0"
export REV="$(dirname "$ROOT")/ph-revision-72492d7"
export TRAIN="$(dirname "$ROOT")/ph-cooperative-eb29c90-v1"
export CASES="$(dirname "$ROOT")/ph-c5-cases-25e419f"
export FRESH=12302a49ef9967d68395d0477f4134de1a8060eed6b20b048c7ca7997c8d22ad
[[ "$SHARD" =~ ^[0-9]+$ && "$SHARDS" =~ ^[1-9][0-9]*$ && $SHARD -lt $SHARDS && $SHARDS -le 8 ]]
test -r "$PH_SIF"
test ! -e "$CASES/test.csv"
(cd "$CASES" && echo "$FRESH  fresh.json
9de0959fe4fa31c13abc5bf5220544765eb905a7d8a7a769c7d60b2e91821b1c  questions.bin" | sha256sum --quiet -c -)
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
parents=""
check() {
    [[ "$2" =~ ^[0-9]+$ ]]
    local fit
    fit=$(awk -v id="$2" -v arm="$1" '$1==id && $3==arm{print $2}' src/requests.txt)
    [[ "$fit" =~ ^f[1-9][0-9]*$ ]]
    cmp "src/$fit/LOCK.md" "$DEST/LOCK.md"
    for file in src/"$fit"/*.py;do cmp "$file" "$DEST/${file##*/}";done
    case "$(sacct -nX -P -j "$2" -o State)" in
        COMPLETED) test -s "jobs/$2/receipts.sha256" ;;
        RUNNING|PENDING|COMPLETING) parents="$parents:$2" ;;
        *) exit 2 ;;
    esac
}
check full "$FULL"
check private "$PRIVATE"
check standard "$STANDARD"
args=()
if [[ -n "$parents" ]];then args+=(--dependency="afterok$parents" --kill-on-invalid-dep=yes);fi
exec 8>>"$TRAIN/src/submit.lock"
flock -x 8
active=$(squeue --me --all -r -h -o '%i')
num=$(printf '%s\n' "$active" | awk 'NF{n++} END{print n+0}')
if (( num>=5 )); then echo "all five slots occupied" >&2; exit 4; fi
if grep -Fq " $tag eval$SHARD " src/requests.txt;then exit 3;fi
while read -r job t arm rest;do
    if [[ "$arm" == "eval$SHARD" ]] && grep -Fxq "$job" <<<"$active";then exit 5;fi
done <src/requests.txt
id=$(sbatch --parsable "${args[@]}" --job-name="ph-c5-eval$SHARD" --chdir="$DEST" \
    --output="$ROOT/jobs/%j.log" "$DEST/run.slurm")
echo "${id%%;*} $tag eval$SHARD $FULL:$PRIVATE:$STANDARD $SHARDS 540" | tee -a src/requests.txt
