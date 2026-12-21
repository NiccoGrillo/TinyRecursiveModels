#!/usr/bin/env bash
# Run in the study root after all three allocated fits have demonstrated progress.
set -euo pipefail
umask 077
[[ $# == 5 && "$1" =~ ^(evaluate|reader)$ && "$2" =~ ^[a-z0-9]+$ ]]
export ROOT=$PWD MODE=$1 DEST="$PWD/$1/src/$2" FITS="$3:$4:$5"
test -r "$PH_SIF"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cmp "$DEST/inputs.txt" solver/data/source.sha256
if [[ "$MODE" == evaluate ]]; then
    echo "5120d52088fb3f8036e62e90103808a79ba58847d8601f9451f40991b0903a62  evaluate/data/test.csv" | sha256sum -c -
fi
if [[ -f "$MODE/src/requests.txt" ]] && grep -Fq " $2 $FITS " "$MODE/src/requests.txt"; then
    echo "Duplicate downstream request" >&2
    exit 3
fi
seeds=(17 53 107)
i=0
for id in "$3" "$4" "$5"; do
    [[ "$id" =~ ^[0-9]+$ ]]
    awk -v id="$id" -v seed="${seeds[$i]}" '$1==id && $3==seed && $4=="none"{ok=1} END{exit !ok}' solver/src/requests.txt
    test -s "solver/jobs/$id/checkpoints/step_5000.pth"
    cmp "$DEST/solver.py" "solver/src/$(awk -v id="$id" '$1==id{print $2}' solver/src/requests.txt)/solver.py"
    i=$((i+1))
done
minutes=300
active=$(squeue --me --all -r -h)
(( $(printf '%s\n' "$active" | awk 'NF{n++}END{print n+0}') < 5 && minutes <= 600 )) || exit 4
id=$(sbatch --parsable --dependency="afterok:$FITS" --kill-on-invalid-dep=yes --time="$minutes" \
    --job-name="ph-maze-$MODE" --chdir="$DEST" --output="$ROOT/$MODE/jobs/%j.log" "$DEST/follow.slurm")
echo "${id%%;*} $2 $FITS $minutes" | tee -a "$MODE/src/requests.txt"
