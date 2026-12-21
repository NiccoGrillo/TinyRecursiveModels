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
cache="$PG/jobs/9702898"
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
extra=()
if [[ "$PH_ARM" != bank ]];then
    extra+=(--bind "$ROOT/jobs/$PH_BANK:$ROOT/jobs/$PH_BANK:ro")
    if [[ "$PRIOR" != none ]];then extra+=(--bind "$PRIOR:$PRIOR:ro"); fi
fi
echo "C5 $PH_ARM job $SLURM_JOB_ID $(date -u)"
gpu=(srun apptainer exec --nv --bind "$ROOT:$ROOT:ro" --bind "$run:$run"
    --bind "$PG/data:$PG/data:ro" --bind "$cache:$cache:ro" --bind "$parents:$parents:ro"
    --bind "$REV/readers:$REV/readers:ro" "${extra[@]}" --pwd "$DEST" "$PH_SIF" python -Bu)
if [[ "$PH_ARM" = bank ]];then
    "${gpu[@]}" c5_bank.py "$PG/data" "$cache" "$parents" "$run"
else
    "${gpu[@]}" c5_train.py "$PG/data" "$ROOT/jobs/$PH_BANK" "$PH_HASH" "$run" "$PH_ARM" "$PRIOR" "$deadline"
fi
cd "$run"
test -s done.json
sha256sum code.txt *.json *.pt >receipts.sha256
echo "Receipts ready"
