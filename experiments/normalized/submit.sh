#!/usr/bin/env bash
# Run from the private solver-only directory. Issue requests serially.
set -euo pipefail
umask 077
[[ $# == 2 || $# == 3 ]]
[[ "$1" =~ ^[a-z0-9]+$ && "$2" =~ ^(17|53|107)$ ]]
export ROOT=$PWD DEST="$PWD/src/$1" SEED=$2 PRIOR=${3:-none}
test "$(basename "$ROOT")" = solver
test -r "$PH_SIF"
test ! -e data/test.csv
test ! -e data/test
if [[ "$PRIOR" != "none" ]]; then
    [[ "$PRIOR" =~ ^[0-9]+$ ]]
    test -s "jobs/$PRIOR/resume.pt"
    awk -v id="$PRIOR" -v s="$SEED" '$1==id && $3==s{ok=1} END{exit !ok}' src/requests.txt
fi
if test -s src/requests.txt && grep -Fq " $1 $SEED $PRIOR " src/requests.txt; then
    echo "Duplicate request" >&2
    exit 3
fi
(cd data && sha256sum --quiet -c source.sha256)
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cmp "$DEST/inputs.txt" data/source.sha256
minutes=540
active=$(squeue --me --all -r -h)
(( $(printf '%s\n' "$active" | awk 'NF{n++}END{print n+0}') < 5 && minutes <= 600 )) || exit 4
id=$(sbatch --parsable --time="$minutes" --job-name="ph-ebr50-$SEED" --chdir="$DEST" \
    --output="$ROOT/jobs/%j.log" "$DEST/train.slurm")
echo "${id%%;*} $1 $SEED $PRIOR $minutes" | tee -a src/requests.txt
