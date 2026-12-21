#!/usr/bin/env bash
# From the isolated evaluation root. Usage: bash src/e1/eval.sh e1 17 LINKED SINGLE PRIVATE
set -euo pipefail
umask 077
[[ $# == 5 && $1 =~ ^e[0-9]+$ && $2 =~ ^(17|53)$ ]]
export ROOT=$PWD
export DEST="$ROOT/src/$1"
export PG="$(dirname "$ROOT")/ph-pairs-54b78e0"
export REV="$(dirname "$ROOT")/ph-revision-72492d7"
export TRAIN="$(dirname "$ROOT")/ph-cooperative-eb29c90-v1"
test -r "$PH_SIF"
test ! -e "$ROOT/cases/test.csv"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd cases && echo '6f0c359053c38b54f460c27814b23376383dbade0ba77ddf16a289a21d801742  fresh.json
09b8426d2665a4be08cb45c211b81db9f6f8489611b180152fa90faaa5a1a178  questions.bin' | sha256sum --quiet -c -)
tag=$1
shift
seed=$1
parents="$2:$3:$4"
check() {
    [[ $2 =~ ^[0-9]+$ ]]
    awk -v id="$2" -v arm="$1" -v fit="$seed" '$1==id && $3==arm && $4<=fit{ok=1} END{exit !ok}' "$TRAIN/src/requests.txt"
    case "$(sacct -nX -P -j "$2" -o State)" in
        COMPLETED) test -s "$TRAIN/jobs/$seed/$2/done.json" ;;
        RUNNING|PENDING|COMPLETING) ;;
        *) exit 2 ;;
    esac
}
check linked "$2"
check single "$3"
check private "$4"
exec 8>>"$TRAIN/src/submit.lock"
flock -x 8
if [[ -f src/requests.txt ]] && grep -Fq " $tag $seed $parents" src/requests.txt; then exit 3; fi
active=$(squeue --me --all -r -h -o '%i')
num=$(printf '%s\n' "$active" | awk 'NF{n++} END{print n+0}')
if (( num>=5 )); then echo "all five slots occupied" >&2; exit 4; fi
id=$(sbatch --parsable --dependency="afterok:$parents" --kill-on-invalid-dep=yes \
    --job-name="ph-c3-eval-$seed" --chdir="$DEST" --output="$ROOT/jobs/%j.log" \
    "$DEST/eval.slurm" "$@")
echo "${id%%;*} $tag $seed $parents" | tee -a src/requests.txt
