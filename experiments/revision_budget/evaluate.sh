#!/usr/bin/env bash
# Single issuer, from the isolated assessment root. Do not mount training inputs.
set -euo pipefail
umask 077
export ROOT=$PWD
[[ $# == 3 && $1 =~ ^[a-z0-9]+$ && $2 =~ ^(17|53)$ && $3 =~ ^[0-9]+$ ]]
tag=$1
seed=$2
long=$3
export DEST="$ROOT/src/$tag"
test -r "$PH_SIF"
test -s data/test.csv
test ! -e data/train.csv
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd data && sha256sum --quiet -c source.sha256)
sha256sum --quiet -c readers.sha256
test -s "readers/${seed}_no_energy_9600.pt"
if [[ $seed == 17 ]]; then old=(9722100 9722645); else old=(9722946 9723224); fi
for j in "${old[@]}" "$long"; do
    [[ $(sacct -nX -P -j "$j" -o State) == COMPLETED ]]
done
copy_fit() {
    local src=$1 dst=$2 ema="ema_$3.pt"
    mkdir -p "$dst"
    for f in config.json done.json "$ema"; do
        test -s "$src/$f"
        if [[ ! -e "$dst/$f" ]]; then cp "$src/$f" "$dst/$f"; fi
        cmp -s "$src/$f" "$dst/$f"
    done
}
for j in "${old[@]}"; do
    copy_fit "$OLD_ROOT/jobs/$j" "$ROOT/jobs/$seed/$j" 8000
done
for arm in paired private; do
    copy_fit "$TRAIN_ROOT/jobs/$long/$arm/$long" "$ROOT/jobs/$seed/$long/$arm" 16000
done
if test -f src/requests.txt && grep -Fq " $tag 150 evaluate $seed " src/requests.txt; then exit 3; fi
active=$(squeue --me --all -r -h)
if (( $(printf '%s\n' "$active" | grep -c . || :) >= 5 )); then echo "no slot" >&2; exit 4; fi
id=$(sbatch --parsable --time=150 --mem=72G --job-name="ph-budget-eval-$seed" --chdir="$DEST" \
      --output="$ROOT/jobs/%j.log" "$DEST/evaluate.slurm" "$seed" "$long")
echo "${id%%;*} $tag 150 evaluate $seed $long" | tee -a src/requests.txt
