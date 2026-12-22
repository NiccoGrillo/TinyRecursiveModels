#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --mem=86G
#SBATCH --time=09:00:00
set -euo pipefail
umask 077
run="$ROOT/jobs/$SLURM_JOB_ID"
parents="$TRAIN/jobs/17"
end=${SLURM_JOB_END_TIME:-$(( $(date +%s) + 14340 ))}
deadline=$((end-420))
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/allocation.txt"
cmp "$0" "$DEST/run.slurm"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cp "$DEST/hashes.txt" "$run/code.txt"
(cd "$PG/data" && sha256sum --quiet -c source.sha256)
(cd "$REV" && sha256sum --quiet -c readers.sha256)
test ! -e "$PG/data/test.csv"
export APPTAINERENV_PYTHONPATH="$PG/data/ebr"
export APPTAINERENV_OMP_NUM_THREADS=3 APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID" APPTAINERENV_WANDB_MODE=disabled
export APPTAINERENV_TRITON_CACHE_DIR="$run/triton" APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="$run/inductor"
export APPTAINERENV_XDG_CACHE_HOME="$run/cache" APPTAINERENV_TORCH_HOME="$run/torch"
export APPTAINERENV_PYTORCH_KERNEL_CACHE_PATH="$run/kernels"
mkdir "$run/kernels"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
test ! -e "$CASES/test.csv"
echo "C6 $SPLIT job $SLURM_JOB_ID shard $SHARD / $SHARDS $(date -u)"
for job in "$FULL" "$PRIVATE" "$UNGATED"; do
    (cd "$ROOT/jobs/$job"; sha256sum --quiet -c receipts.sha256; test -s final.pt)
done
srun apptainer exec --nv --bind "$ROOT:$ROOT:ro" --bind "$run:$run" \
    --bind "$PG/data:$PG/data:ro" --bind "$parents:$parents:ro" \
    --bind "$CASES:$CASES:ro" --bind "$REV/readers:$REV/readers:ro" \
    --pwd "$DEST" "$PH_SIF" python -Bu c6_evaluate.py "$PG/data" "$REV/readers" \
    "$parents" "$CASES" "$run" "$ROOT/jobs/$FULL" "$ROOT/jobs/$PRIVATE" "$ROOT/jobs/$UNGATED" \
    --fresh-sha "$FRESH" --split "$SPLIT" --shard "$SHARD" --shards "$SHARDS"
cd "$run"
test -s sealed.json
sha256sum code.txt frozen.json timing.json sealed.json predictions.npz >receipts.sha256
echo "Receipts ready"
