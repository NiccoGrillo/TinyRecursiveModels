#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=72G
#SBATCH --time=04:00:00
set -euo pipefail
umask 077
run="$ROOT/jobs/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm.txt"
cp "$0" "$run/actual.slurm"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cp "$DEST/hashes.txt" "$run/code.txt"
(cd "$ROOT/data" && sha256sum --quiet -c source.sha256)
cd "$ROOT"
printf "%s  official.csv\n" "$OFFICIAL_SHA" | sha256sum --quiet -c -
export APPTAINERENV_OMP_NUM_THREADS=3 APPTAINERENV_OPENBLAS_NUM_THREADS=1 APPTAINERENV_MKL_NUM_THREADS=1
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1 APPTAINERENV_WANDB_MODE=disabled
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID" APPTAINERENV_TRITON_CACHE_DIR="$run/triton"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
if [[ $TASK == maze || $TASK == editor ]]; then
    sha256sum --quiet -c readers.sha256
    export APPTAINERENV_PYTHONPATH="$ROOT/data/ebr"
    args=("$TASK.py" "$ROOT" "$run" "$ROOT/official.csv")
    receipts=(score.json timing.json sealed.json environment.json)
elif [[ $TASK == sudoku ]]; then
    export APPTAINERENV_PYTHONPATH="$DEST"
    args=(-m experiments.official_eval.sudoku "$ROOT/data" "$ROOT/official.csv" "$run" --sha256 "$OFFICIAL_SHA" --shard "$SHARD" --shards "$SHARDS")
    receipts=(done.json frozen.json locked.json)
else
    exit 2
fi
printf 'Starting %s shard %s/%s on %s at %s\n' "$TASK" "$SHARD" "$SHARDS" "$SLURMD_NODENAME" "$(date -u)"
srun apptainer exec --nv --bind "$ROOT:$ROOT:ro" --bind "$run:$run" --pwd "$DEST" \
    "$PH_SIF" python -u "${args[@]}"
cd "$run"
for name in "${receipts[@]}"; do test -s "$name"; done
sha256sum "${receipts[@]}" code.txt actual.slurm > receipts.sha256
echo "All receipts ready"
