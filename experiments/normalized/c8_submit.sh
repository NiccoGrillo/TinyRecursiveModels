#!/usr/bin/env bash
# From the Isambard normalized project root.
set -euo pipefail
umask 077
[[ $# == 2 && "$1" =~ ^c8(fit|score)[1-9][0-9]*$ ]]
tag=$1
export ROOT=$PWD DEST=$PWD/c8/src/$1
test -r "$PH_SIF"
exec 8>>selector/src/submit.lock
flock -x 8
mkdir -p c8/jobs
ledger=c8/requests.txt
touch "$ledger"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cmp "$DEST/inputs.txt" "$ROOT/solver/data/source.sha256"
active=$(squeue --me --all -r -h -o '%i')
num=$(printf '%s\n' "$active" | awk 'NF{n++}END{print n+0}')
if ((num>=5));then echo "Queue full" >&2; exit 4; fi
flags=()
if [[ $tag == c8fit* ]]; then
    [[ "$2" =~ ^(tied|split)_(mean|pair)$ ]]
    export ARM=$2 PARENT=17
    script=c8_train.slurm
    limit=540
else
    [[ "$2" =~ ^[0-9]+:[0-9]+:[0-9]+:[0-9]+$ ]]
    export ARM=score PARENT=$2
    script=c8_score.slurm
    limit=240
    IFS=: read -r -a ids <<< "$PARENT"
    arms=(tied_mean tied_pair split_mean split_pair)
    deps=""
    for i in 0 1 2 3;do
        job=${ids[$i]}
        version=$(awk -v j="$job" -v s="${arms[$i]}" '$1==j && $3==s{print $2}' "$ledger")
        [[ "$version" =~ ^c8fit[0-9]+$ ]]
        cmp "$DEST/fit.txt" "$ROOT/c8/src/$version/hashes.txt"
        if grep -Fxq "$job" <<< "$active";then
            deps+=":$job"
        else
            success=$(sacct -XPn -j "$job" -o JobIDRaw,State,ExitCode | cut -d'|' -f1-3)
            [[ "$success" == "$job|COMPLETED|0:0" ]]
            test -s "c8/jobs/$job/receipts.sha256"
        fi
    done
    if [[ -n "$deps" ]];then flags+=(--dependency="afterok$deps" --kill-on-invalid-dep=yes);fi
fi
if grep -Fq " $tag $ARM " "$ledger";then echo 'Already requested' >&2;exit 3;fi
id=$(sbatch --parsable --time="$limit" --job-name="ph-c8-$ARM" --chdir="$DEST" \
    --output="$ROOT/c8/jobs/%j.log" "${flags[@]}" "$DEST/$script")
echo "${id%%;*} $tag $ARM $PARENT $limit" |tee -a "$ledger"
