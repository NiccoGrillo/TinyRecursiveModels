#!/usr/bin/env bash
# Run in the task directory. Only one foreground issuer in the campaign.
set -euo pipefail
umask 077
[[ $# == 3 && $1 =~ ^(sudoku|maze|editor)$ && $2 =~ ^[a-z0-9]+$ && $3 =~ ^[012]$ ]]
export ROOT=$PWD TASK=$1 DEST="$PWD/src/$2" SHARD=$3
test "$(basename "$ROOT")" = "$TASK"
test -r "$PH_SIF"
if [[ $TASK == sudoku ]]; then
    export SHARDS=3 OFFICIAL_SHA=a2fd52aea23d331d5b4ee723c856236e838a9fb9a70e66f4e0e0cf26c338c6a8
    minutes=240
else
    test "$SHARD" = 0
    export SHARDS=1 OFFICIAL_SHA=5120d52088fb3f8036e62e90103808a79ba58847d8601f9451f40991b0903a62
    minutes=180
    if [[ $TASK == editor ]]; then minutes=90; fi
    sha256sum --quiet -c readers.sha256
fi
printf "%s  official.csv\n" "$OFFICIAL_SHA" | sha256sum --quiet -c -
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd data && sha256sum --quiet -c source.sha256)
if test -f src/requests.txt && grep -Fq " $2 $TASK $SHARD " src/requests.txt; then
    echo "already issued" >&2
    exit 3
fi
active=$(squeue --me --all -r -h)
(( $(printf '%s\n' "$active" | awk 'NF{n++}END{print n+0}') < 5 && minutes <= 600 )) || exit 4
id=$(sbatch --parsable --time="$minutes" --job-name="ph-bench-$TASK$SHARD" --chdir="$DEST" \
    --output="$ROOT/jobs/%j.log" "$DEST/evaluate.slurm")
echo "${id%%;*} $2 $TASK $SHARD $minutes" | tee -a src/requests.txt
