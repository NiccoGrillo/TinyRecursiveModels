#!/usr/bin/env bash
# From the standardized study root with an authenticated fit receipt.
set -euo pipefail
umask 077
[[ $# == 3 && $1 =~ ^q[0-9]+$ && $2 =~ ^[0-9]+$ && $3 =~ ^[0-9a-f]{64}$ ]]
export ROOT=$PWD DEST="$PWD/score/src/$1" FIT="$PWD/selector/jobs/$2" DIGEST="$3"
test -r "$PH_SIF"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
test "$(sacct -nX -P -j "$2" -o State)" = COMPLETED
(cd "$FIT" && sha256sum --quiet -c receipts.sha256 && cmp code.txt "$DEST/training.txt")
echo "$DIGEST  $FIT/aggregate.json" | sha256sum --quiet -c -
echo "5120d52088fb3f8036e62e90103808a79ba58847d8601f9451f40991b0903a62  evaluate/data/test.csv" | sha256sum --quiet -c -
exec 8>>selector/src/submit.lock
flock -x 8
if [[ -f score/src/requests.txt ]] && grep -Fq " $1 $2 " score/src/requests.txt; then exit 3; fi
active=$(squeue --me --all -r -h -o '%i')
num=$(printf '%s\n' "$active" | awk 'NF{n++} END{print n+0}')
if (( num>=5 )); then echo "all five slots occupied" >&2; exit 4; fi
id=$(sbatch --parsable --job-name=ph-a3-score --chdir="$DEST" --output="$ROOT/score/jobs/%j.log" "$DEST/score_selector.slurm")
echo "${id%%;*} $1 $2 $3 60" | tee -a score/src/requests.txt
