#!/usr/bin/env bash
# From the Isambard normalized project root.
set -euo pipefail
umask 077
[[ $# == 2 && "$1" =~ ^c11(fit|score)[1-9][0-9]*$ ]]
tag=$1
export ROOT=$PWD DEST=$PWD/c11/src/$1
test -r "$PH_SIF"
exec 8>>selector/src/submit.lock
flock -x 8
mkdir -p c11/jobs
ledger=c11/requests.txt
touch "$ledger"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cmp "$DEST/inputs.txt" "$ROOT/solver/data/source.sha256"
active=$(squeue --me --all -r -h -o '%i')
num=$(printf '%s\n' "$active" | awk 'NF{n++}END{print n+0}')
if ((num>=5));then echo "Queue full" >&2; exit 4; fi
flags=()
if [[ $tag == c11fit* ]]; then
    [[ "$2" =~ ^(solo|solo_team|peer|peer_team)$ ]]
    export ARM=$2
    export PARENT=9834158:9834255:9834261:9834265
    export PRIOR=${C11_RESUME:-none}
    if [[ "$PRIOR" != none ]];then
        [[ "$PRIOR" =~ ^[0-9]+$ ]]
        cmp "$DEST/hashes.txt" "c11/jobs/$PRIOR/code.txt"
        test -s "c11/jobs/$PRIOR/resume.pt"
        test -s "c11/jobs/$PRIOR/saved.json"
        if grep -Fxq "$PRIOR" <<< "$active";then exit 5;fi
    fi
    for old in 9834158 9834255 9834261 9834265;do
        cmp "$DEST/fold1.sha256" "c7/jobs/$old/code.txt"
        test -s "c7/jobs/$old/solver.pth"
    done
    script=c11_train.slurm
    limit=540
else
    [[ "$2" =~ ^[0-9]+:[0-9]+:[0-9]+:[0-9]+$ ]]
    export ARM=score PARENT=$2
    script=c11_score.slurm
    limit=300
    IFS=: read -r -a ids <<< "$PARENT"
    arms=(solo solo_team peer peer_team)
    deps=""
    for i in 0 1 2 3;do
        job=${ids[$i]}
        version=$(awk -v j="$job" -v s="${arms[$i]}" '$1==j && $3==s{print $2}' "$ledger")
        [[ "$version" =~ ^c11fit[0-9]+$ ]]
        cmp "$DEST/fit.txt" "$ROOT/c11/src/$version/hashes.txt"
        if grep -Fxq "$job" <<< "$active";then
            deps+=":$job"
        else
            success=$(sacct -XPn -j "$job" -o JobIDRaw,State,ExitCode | cut -d'|' -f1-3)
            [[ "$success" == "$job|COMPLETED|0:0" ]]
            test -s "c11/jobs/$job/receipts.sha256"
        fi
    done
    if [[ -n "$deps" ]];then flags+=(--dependency="afterok$deps" --kill-on-invalid-dep=yes);fi
fi
if grep -Fq " $tag $ARM " "$ledger" && [[ "${PRIOR:-none}" == none ]];then echo 'Already requested' >&2;exit 3;fi
id=$(sbatch --parsable --time="$limit" --job-name="ph-c11-$ARM" --chdir="$DEST" \
    --output="$ROOT/c11/jobs/%j.log" "${flags[@]}" "$DEST/$script")
echo "${id%%;*} $tag $ARM $PARENT $limit" |tee -a "$ledger"
