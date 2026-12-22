#!/usr/bin/env bash
# From normalized root. Count every running or pending user job.
set -euo pipefail
umask 077
[[ $# == 2 && "$1" =~ ^w(fit|score)[1-9][0-9]*$ ]]
tag=$1
export ROOT=$PWD DEST=$PWD/width/src/$tag
test -r "$PH_SIF"
exec 8>>selector/src/submit.lock
flock -x 8
mkdir -p width/jobs
ledger=width/requests.txt
touch "$ledger"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cmp "$DEST/inputs.txt" "$ROOT/solver/data/source.sha256"
active=$(squeue --me --all -r -h -o '%i')
num=$(printf '%s\n' "$active" | awk 'NF{n++}END{print n+0}')
if ((num>=5));then echo "Queue full" >&2; exit 4; fi
flags=()
if [[ $tag == wfit* ]]; then
    case "$2" in
      17) PARENT=9772335 ;;
      53) PARENT=9772336 ;;
      107) PARENT=9772337 ;;
      *) exit 5 ;;
    esac
    export SEED="$2" PARENT
    arm=seed$SEED
    script=width_fit.slurm
    limit=540
    test -s "$ROOT/solver/jobs/$PARENT/solver.pth"
else
    [[ "$2" =~ ^[0-9]+:[0-9]+:[0-9]+$ ]]
    export PARENT=$2
    arm=score
    script=width_score.slurm
    limit=240
    IFS=: read -r -a ids <<< "$PARENT"
    seeds=(17 53 107)
    deps=""
    for i in 0 1 2; do
        job=${ids[$i]}
        version=$(awk -v j="$job" -v s="seed${seeds[$i]}" '$1==j && $3==s{print $2}' "$ledger")
        [[ "$version" =~ ^wfit[0-9]+$ ]]
        cmp "$DEST/fit.txt" "$ROOT/width/src/$version/hashes.txt"
        if grep -Fxq "$job" <<< "$active"; then
            deps+=":$job"
        else
            success=$(sacct -XPn -j "$job" -o JobIDRaw,State,ExitCode | cut -d'|' -f1-3)
            [[ "$success" == "$job|COMPLETED|0:0" ]]
            test -s "width/jobs/$job/receipts.sha256"
        fi
    done
    if [[ -n "$deps" ]]; then flags+=(--dependency="afterok$deps" --kill-on-invalid-dep=yes); fi
fi
if grep -Fq " $tag $arm " "$ledger";then echo 'Already requested' >&2; exit 3;fi
id=$(sbatch --parsable --time="$limit" --job-name="ph-w1-$arm" --chdir="$DEST" \
    --output="$ROOT/width/jobs/%j.log" "${flags[@]}" "$DEST/$script")
echo "${id%%;*} $tag $arm $PARENT $limit" |tee -a "$ledger"
