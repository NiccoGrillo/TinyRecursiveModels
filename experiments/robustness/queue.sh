#!/usr/bin/env bash
# Run from the private task root. One foreground submitting process.
set -euo pipefail
umask 077
[[ $# == 3 && $1 =~ ^(official|fresh|maze)$ && $2 =~ ^[a-z0-9]+$ && $3 =~ ^[012]$ ]]
export ROOT=$PWD SAMPLE=$1 DEST="$PWD/src/$2" SHARD=$3
test -r "$PH_SIF"
minutes=240
export SHARDS=1 TASK=sudoku
case "$SAMPLE" in
    maze)
        export TASK=maze INPUT="$DEST/challenge.csv"
        export TEST_SHA=2f8b377a41bb4cfe9c7045b8f539493da3620900a45ad7eb2b4d311c5c943243
        sha256sum --quiet -c readers.sha256 ;;
    fresh)
        export INPUT="$PWD/stress.npz"
        export TEST_SHA=e225d8e38f586810cdc3b5102ee75c986d54d557f5c989cc3c6e681b357d3879 ;;
    official)
        export SHARDS=3 INPUT="$PWD/official.csv"
        export TEST_SHA=a2fd52aea23d331d5b4ee723c856236e838a9fb9a70e66f4e0e0cf26c338c6a8 ;;
esac
test "$(basename "$ROOT")" = "$TASK"
(( SHARD < SHARDS ))
printf "%s  %s\n" "$TEST_SHA" "$INPUT" | sha256sum --quiet -c -
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd data && sha256sum --quiet -c source.sha256)
if test -f src/requests.txt && grep -Fq " $2 $SAMPLE $SHARD " src/requests.txt; then
    echo "already issued" >&2
    exit 3
fi
active=$(squeue --me --all -r -h)
(( $(printf '%s\n' "$active" | awk 'NF{n++}END{print n+0}') < 5 && minutes <= 600 )) || exit 4
id=$(sbatch --parsable --time="$minutes" --job-name="ph-rob-$SAMPLE$SHARD" --chdir="$DEST" \
    --output="$ROOT/jobs/%j.log" "$DEST/evaluate.slurm")
echo "${id%%;*} $2 $SAMPLE $SHARD $minutes" | tee -a src/requests.txt
