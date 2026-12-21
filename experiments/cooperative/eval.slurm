#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=72G
#SBATCH --time=09:00:00
set -euo pipefail
umask 077
seed=$1
shift
run="$ROOT/jobs/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm.txt"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd "$PG/data" && sha256sum --quiet -c source.sha256)
(cd "$REV" && sha256sum --quiet -c readers.sha256)
cmp "$0" "$DEST/eval.slurm"
cp "$DEST/hashes.txt" "$run/code.txt"
test ! -e "$PG/data/test.csv"
test ! -e "$ROOT/cases/test.csv"
fresh=6f0c359053c38b54f460c27814b23376383dbade0ba77ddf16a289a21d801742
args=()
mounts=()
for arm in linked single private; do
    fit="$TRAIN/jobs/$seed/$1"
    shift
    hash=$(python3 -c 'import json,sys
d=json.load(open(sys.argv[1]))
assert (d["arm"], d["seed"], d["step"]) == (sys.argv[2],int(sys.argv[3]),6000)
print(d["sha256"])' "$fit/done.json" "$arm" "$seed")
    [[ $hash =~ ^[0-9a-f]{64}$ ]]
    args+=(--fit "$arm" "$fit/ema_6000.pt" "$hash")
    mounts+=(--bind "$fit:$fit:ro")
done
export APPTAINERENV_PYTHONPATH="$PG/data/ebr"
export APPTAINERENV_OMP_NUM_THREADS=3 APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID" APPTAINERENV_WANDB_MODE=disabled
export APPTAINERENV_TRITON_CACHE_DIR="$run/triton"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
srun apptainer exec --nv --bind "$ROOT:$ROOT:ro" --bind "$run:$run" \
    --bind "$PG/data:$PG/data:ro" --bind "$REV/readers:$REV/readers:ro" \
    "${mounts[@]}" --pwd "$DEST" "$PH_SIF" python -u evaluate.py \
    "$PG/data" "$REV/readers" "$ROOT/cases" "$run" "$seed" --fresh-sha "$fresh" "${args[@]}"
test -s "$run/sealed.json"
(cd "$run" && sha256sum code.txt frozen.json timing.json sealed.json predictions.npz > receipts.sha256)
