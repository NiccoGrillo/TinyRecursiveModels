#!/usr/bin/env bash
# From the standardized study root with PH_SIF set.
# Submit the two dependent jobs in order, never exceeding five live requests.
# An optional final argument limits how many minutes to wait for queue space.
set -euo pipefail
umask 077
[[ $# == 6 || $# == 7 ]]
train=$1
score=$2
[[ "$train" =~ ^roles[1-9][0-9]*$ && "$score" =~ ^roleeval[1-9][0-9]*$ ]]
parents=("$3" "$4" "$5" "$6")
minutes=${7:-0}
[[ "$minutes" =~ ^[0-9]+$ && "$minutes" -le 540 ]]
until_time=$((SECONDS+60*minutes))
test -r "$PH_SIF"
ledger=c7/requests.txt
test -s "$ledger"
for k in 0 1 2 3; do
    [[ "${parents[k]}" =~ ^[0-9]+$ ]]
    grep -Eq "^${parents[k]} fold1 fold$k (701|709|719|727) 540$" "$ledger"
done
export TEACHERS="$3:$4:$5:$6" PRIOR=none
export FIT="$PWD/selector/jobs/9787808"
export DIGEST=ab084d1d4687de16556232b5719e874f31944c3ef1a2218c75ded3f0d175eee2
export ROOT="$PWD/c7" DEST="$PWD/c7/src/$train"
test ! -e "$ROOT/data/test.csv"
test ! -e "$ROOT/data/test"
(cd "$ROOT/data" && sha256sum --quiet -c source.sha256)
cmp "$DEST/inputs.txt" "$ROOT/data/source.sha256"
cmp "$DEST/hashes.txt" "c7eval/src/$score/roles.sha256"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd "c7eval/src/$score" && sha256sum --quiet -c hashes.txt)
echo "$DIGEST  $FIT/aggregate.json"|sha256sum --quiet -c -
mkdir -p c7eval/jobs
exec 8>>selector/src/submit.lock
while : ; do
    flock -x 8
    fit=$(awk -v v="$train" '$2==v && $3=="roles"{print $1}' "$ledger")
    if [[ -z "$fit" ]]; then
        tag=$train arm=roles prior=$TEACHERS limit=540 script=roles_train.slurm
        out="$PWD/c7/jobs"
    else
        [[ "$fit" =~ ^[0-9]+$ ]]
        grep -Fxq "$fit $train roles $TEACHERS 540" "$ledger"
        if grep -Fq " $score evaluation " "$ledger"; then
            grep -E "^[0-9]+ $score evaluation $fit 120$" "$ledger"
            exit 0
        fi
        tag=$score arm=evaluation prior=$fit limit=120 script=roles_eval.slurm
        out="$PWD/c7eval/jobs"
        export ROOT="$PWD" DEST="$PWD/c7eval/src/$tag" PARENT=$fit
    fi
    active=$(squeue --me --all -r -h -o '%i')
    num=$(printf '%s\n' "$active" | awk 'NF{n++}END{print n+0}')
    if ((num>=5)); then
        flock -u 8
        if ((SECONDS>=until_time)); then echo 'Five slots occupied' >&2; exit 4; fi
        sleep 90
        continue
    fi
    deps=""
    IFS=: read -r -a ids <<< "$prior"
    for parent in "${ids[@]}"; do
        if grep -Fxq "$parent" <<< "$active"; then
            deps+=":$parent"
        else
            success=$(sacct -XPn -j "$parent" -o JobIDRaw,State,ExitCode | cut -d'|' -f1-3)
            [[ "$success" == "$parent|COMPLETED|0:0" ]]
            if [[ "$arm" == roles ]]; then
                test -s "c7/jobs/$parent/solver.pth"
            else
                test -s "c7/jobs/$parent/done.json"
            fi
        fi
    done
    flags=()
    if [[ -n "$deps" ]]; then flags+=(--dependency="afterok$deps" --kill-on-invalid-dep=yes); fi
    id=$(sbatch --parsable --time="$limit" --job-name="ph-c7-$arm" --chdir="$DEST" \
        --output="$out/%j.log" "${flags[@]}" "$DEST/$script")
    id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]]
    echo "$id $tag $arm $prior $limit" | tee -a "$ledger"
    flock -u 8
    if [[ "$arm" == evaluation ]]; then exit 0; fi
    sleep 3
done
