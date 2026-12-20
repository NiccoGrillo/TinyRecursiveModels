#!/usr/bin/env bash
# One foreground issuer only. Count all jobs owned by this user across the cluster.
set -euo pipefail
umask 077
export ROOT=$PWD
tag=$1
minutes=$2
shift 2
[[ $tag =~ ^[a-z0-9]+$ && $minutes =~ ^[1-9][0-9]*$ && $minutes -le 540 ]]
export DEST="$ROOT/src/$tag"
test -r "$PH_SIF"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd data && sha256sum --quiet -c source.sha256)
case "$1" in
  cache|audit|train)
    [[ $2 =~ ^(17|53)$ ]]
    test ! -f data/test.csv
    test -s "$DEST/pg.py"
    if [[ $1 == cache ]]; then [[ $# == 2 ]]
    elif [[ $1 == audit ]]; then
      [[ $# == 3 && $3 =~ ^[0-9]+$ ]]; test -s "jobs/$3/ready.json"
    else
      [[ $# == 5 && $3 =~ ^[0-9]+$ && $4 =~ ^[0-9]+$ && $5 =~ ^(paired|single|none)$ ]]
      test -s "jobs/$3/done.json"
      for j in "$3" "$4"; do [[ $(sacct -nX -P -j "$j" -o State) == COMPLETED ]]; done
    fi ;;
  live)
    [[ $# == 3 && $2 == 9682669 && $3 =~ ^(17|53|released)$ ]]
    test -s data/test.csv
    test -s "$DEST/live.py"
    sha256sum --quiet -c readers.sha256 ;;
  *) exit 2 ;;
esac
if test -f src/requests.txt && grep -Fq " $tag $minutes $*" src/requests.txt; then
    echo "already issued" >&2
    exit 3
fi
jobs=$(squeue --me --all -r -h)
if (( $(printf '%s\n' "$jobs" | grep -c . || :) >= 5 )); then echo "no slot" >&2; exit 4; fi
name="$*"
name=${name// /-}
id=$(sbatch --parsable --time="$minutes" --mem=72G --job-name="ph-$name" --chdir="$DEST" \
      --output="$ROOT/jobs/%j.log" "$DEST/decision.slurm" "$@")
echo "${id%%;*} $tag $minutes $*" | tee -a src/requests.txt
