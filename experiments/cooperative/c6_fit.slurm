#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --mem=86G
#SBATCH --time=06:00:00
set -euo pipefail
umask 077
run="$ROOT/jobs/$SLURM_JOB_ID"
cache="$PG/jobs/9702898"
parents="$TRAIN/jobs/17"
end=${SLURM_JOB_END_TIME:-$(( $(date +%s) + 21540 ))}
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
export APPTAINERENV_SLURM_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK"
extra=()
if [[ "$PRIOR" != none ]];then extra+=(--bind "$PRIOR:$PRIOR:ro"); fi
gpu=(srun apptainer exec --nv --bind "$ROOT:$ROOT:ro" --bind "$run:$run"
    --bind "$PG/data:$PG/data:ro" --bind "$cache:$cache:ro" --bind "$parents:$parents:ro"
    --bind "$REV/readers:$REV/readers:ro" "${extra[@]}" --pwd "$DEST" "$PH_SIF")
echo "C6 $PH_ARM job $SLURM_JOB_ID $(date -u)"
IFS=: read -ra jobs <<< "$PH_BANK"
for j in "${jobs[@]}";do
    (cd "$ROOT/jobs/$j";sha256sum --quiet -c receipts.sha256;test -s bank.pt)
done
"${gpu[@]}" python -Bu c6_train.py "$PG/data" "$ROOT" "$PH_BANK" "$ROOT/inputs/training.json" \
    "$PH_HASH" "$run" "$PH_ARM" "$PRIOR" "$deadline"
cd "$run"
test -s done.json
sha256sum code.txt *.json *.pt >receipts.sha256
echo "Receipts ready"
