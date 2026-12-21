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
[[ "$tag" =~ ^f[1-9][0-9]*$ && "$arm" =~ ^(full|standard|private)$ && $# -ge 3 && $# -le 4 ]]
limit=360
export PH_BANK=$3 PH_HASH=receipt
[[ "$PH_BANK" =~ ^[0-9]+$ ]]
grep -Fxq "$PH_BANK h2 bank none none 60" src/requests.txt
cmp src/h2/c5_bank.py "$DEST/c5_bank.py"
cmp src/h2/LOCK.md "$DEST/LOCK.md"
echo '20fdac0c35ed8ef098d0ddfc599173a498fc41166c54cd354b56f2b1fe71ec97  src/h2/hashes.txt' | sha256sum --quiet -c -
dep=()
case "$(sacct -nX -P -j "$PH_BANK" -o State)" in
    COMPLETED) test -s "$ROOT/jobs/$PH_BANK/receipts.sha256" ;;
    PENDING|RUNNING|COMPLETING) dep+=(--dependency="afterok:$PH_BANK" --kill-on-invalid-dep=yes) ;;
    *) exit 2 ;;
esac
if [[ $# = 4 ]];then
    parent=$4
    [[ "$parent" =~ ^[0-9]+$ ]]
    export PRIOR="$ROOT/jobs/$parent"
    cmp "$PRIOR/code.txt" "$DEST/hashes.txt"
    test -s "$PRIOR/progress.json"
    test ! -f "$PRIOR/done.json"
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
id=$(sbatch --parsable "${dep[@]}" --time="$limit" --job-name="ph-c5-$arm" --chdir="$DEST" --output="$ROOT/jobs/%j.log" "$DEST/run.slurm")
echo "${id%%;*} $tag $arm $parent $PH_BANK $limit" | tee -a src/requests.txt
