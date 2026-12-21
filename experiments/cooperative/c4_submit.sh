#!/usr/bin/env bash
# One C4 job with all stages. Run from a fresh C4 root. Optional second argument is a verified interrupted job ID.
set -euo pipefail
umask 077
[[ $# == 1 || $# == 2 ]]
[[ $1 =~ ^w[1-9][0-9]*$ ]]
export ROOT=$PWD DEST="$PWD/src/$1"
export PG="$(dirname "$ROOT")/ph-pairs-54b78e0"
export REV="$(dirname "$ROOT")/ph-revision-72492d7"
export TRAIN="$(dirname "$ROOT")/ph-cooperative-eb29c90-v1"
test -r "$PH_SIF"
test ! -e "$PG/data/test.csv"
test -r "$PG/jobs/9702898/done.json"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd "$TRAIN/jobs/17" && echo '111b6821937fffa22cb1c74cf0b09f27636bc7f7c74cedf779494751bdffb822  9781438/ema_6000.pt
f8bcc0fe84727cb821fb81e56829387bf3ffe978bfc831dc905ae370ec705e8e  9781371/ema_6000.pt'|sha256sum --quiet -c -)
parent=${2:-none}
export PRIOR=none
if [[ $parent != none ]];then
    [[ "$parent" =~ ^[0-9]+$ ]]
    export PRIOR="$ROOT/jobs/$parent"
    test -s "$PRIOR/resume.pt"
    test ! -f "$PRIOR/done.json"
    cmp "$PRIOR/code.txt" "$DEST/hashes.txt"
fi
exec 8>>"$TRAIN/src/submit.lock"
flock -x 8
active=$(squeue --me --all -r -h -o '%i')
num=$(printf '%s\n' "$active" | awk 'NF{n++} END{print n+0}')
if (( num>=5 )); then echo "all five slots occupied" >&2; exit 4; fi
if [[ -f src/requests.txt ]];then
    if grep -Fq " $1 17 $parent " src/requests.txt;then exit 3;fi
    while read -r job rest; do
        if grep -Fxq "$job" <<<"$active";then exit 5;fi
    done < src/requests.txt
fi
id=$(sbatch --parsable --job-name=ph-c4-17 --chdir="$DEST" --output="$ROOT/jobs/%j.log" "$DEST/run.slurm")
echo "${id%%;*} $1 17 $parent 240" | tee -a src/requests.txt
