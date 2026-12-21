#!/usr/bin/env bash
# From the standardized study root with an authenticated reader collection.
set -euo pipefail
umask 077
[[ $# == 1 && $1 =~ ^r[0-9]+$ ]]
export ROOT=$PWD DEST="$PWD/selector/src/$1"
test -r "$PH_SIF"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd reader/jobs/9774300 && sha256sum --quiet -c receipts.sha256)
echo "647c0a9606648c9e0f16babc35d16c0eade38127477ff49e1e4517e882293b7e  reader/jobs/9774300/aggregate.json" | sha256sum --quiet -c -
exec 8>>selector/src/submit.lock
flock -x 8
if [[ -f selector/src/requests.txt ]] && grep -Fq " $1 9774300 " selector/src/requests.txt; then exit 3; fi
active=$(squeue --me --all -r -h -o '%i')
num=$(printf '%s\n' "$active" | awk 'NF{n++} END{print n+0}')
if (( num>=5 )); then echo "all five slots occupied" >&2; exit 4; fi
id=$(sbatch --parsable --job-name=ph-a3-reader --chdir="$DEST" --output="$ROOT/selector/jobs/%j.log" "$DEST/selector.slurm")
echo "${id%%;*} $1 9774300 180" | tee -a selector/src/requests.txt
