#!/usr/bin/env bash
# From the Isambard C3 staging root. One job per arm, two serial fits.
set -euo pipefail
umask 077
export ROOT=$PWD
export PG="$(dirname "$ROOT")/ph-pairs-54b78e0"
export REV="$(dirname "$ROOT")/ph-revision-72492d7"
tag=$1
arm=$2
first=${3:-17}
parent=${4:-none}
[[ $# -ge 2 && $# -le 4 && $tag =~ ^c[1-9][0-9]*$ && $arm =~ ^(single|linked|private)$ ]]
[[ $first =~ ^(17|53)$ && $parent =~ ^(none|[0-9]+)$ ]]
export DEST="$ROOT/src/$tag"
test -r "$PH_SIF"
test ! -f "$PG/data/test.csv"
test -s "$PG/jobs/9702898/done.json"
test -s "$PG/jobs/9702899/done.json"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
if [[ $parent != none ]]; then
    test -s "jobs/$first/$parent/resume.pt"
    test -s "jobs/$first/$parent/progress.json"
    test ! -f "jobs/$first/$parent/done.json"
fi
exec 8>>src/submit.lock
flock -x 8
if [[ -f src/requests.txt ]] && grep -Fq " $tag $arm $first $parent" src/requests.txt; then exit 3; fi
active=$(squeue --me --all -r -h -o '%i')
num=$(printf '%s\n' "$active" | awk 'NF{n++} END{print n+0}')
if (( num>=5 )); then echo "all five slots occupied" >&2; exit 4; fi
if [[ -f src/requests.txt ]]; then
    while read -r job prior_tag method rest; do
        if grep -Fxq "$job" <<<"$active" && [[ $arm == "$method" ]]; then exit 5; fi
    done < src/requests.txt
fi
id=$(sbatch --parsable --job-name="ph-c3-$arm" --chdir="$DEST" \
    --output="$ROOT/jobs/%j.log" "$DEST/run.slurm" "$arm" "$first" "$parent")
echo "${id%%;*} $tag $arm $first $parent" | tee -a src/requests.txt
