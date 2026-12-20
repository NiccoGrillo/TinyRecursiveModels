#!/usr/bin/env bash
# One foreground issuer only. Both fits share a GPU sequentially.
set -euo pipefail
umask 077
tag=$1
arm=$2
shift 2
[[ $tag =~ ^[a-z0-9]+$ && $arm =~ ^(paired|single|none)$ && $# == 6 && $1 == 17 && $4 == 53 ]]
export ROOT=$PWD DEST="$PWD/src/$tag"
test ! -f data/test.csv
test -r "$PH_SIF"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd data && sha256sum --quiet -c source.sha256)
(cd src/sequence && sha256sum --quiet -c hashes.txt)
for j in "$2" "$3" "$5" "$6"; do
    [[ $j =~ ^[0-9]+$ && $(sacct -nX -P -j "$j" -o State) == COMPLETED ]]
done
test -s "jobs/$2/done.json"
test -s "jobs/$5/done.json"
python3 - "$3" "$6" <<'PY'
import json
from pathlib import Path
import sys
total = 0.
for item in sys.argv[1:]:
    audit = json.loads((Path("jobs") / item / "audit.json").read_text())
    if audit["status"] != "pass":
        raise RuntimeError("preflight failed")
    total += audit["estimated_hours"]
if not 0 < total < 6.8:
    raise RuntimeError("submit separately with queue.sh")
PY
if grep -Fq " $tag 480 sequence $arm " src/requests.txt; then exit 3; fi
jobs=$(squeue --me --all -r -h)
if (( $(printf '%s\n' "$jobs" | grep -c . || :) >= 5 )); then echo "no slot" >&2; exit 4; fi
id=$(sbatch --parsable --job-name="ph-pg-$arm" --chdir="$DEST" --output="$ROOT/jobs/%j.log" \
      "$ROOT/src/sequence/sequence.slurm" "$arm" "$@")
echo "${id%%;*} $tag 480 sequence $arm $*" | tee -a src/requests.txt
