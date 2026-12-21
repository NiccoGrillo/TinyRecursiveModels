#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH --time=03:00:00
set -euo pipefail
umask 077
run="$ROOT/selector/jobs/$SLURM_JOB_ID"
reader="$ROOT/reader/jobs/9774300"
train="$ROOT/solver/jobs/9772335/arrays/train"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/allocation.txt"
cmp "$0" "$DEST/selector.slurm"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cp "$DEST/hashes.txt" "$run/code.txt"
(cd "$reader" && sha256sum --quiet -c receipts.sha256)
export APPTAINERENV_OMP_NUM_THREADS=3 APPTAINERENV_OPENBLAS_NUM_THREADS=1 APPTAINERENV_MKL_NUM_THREADS=1
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1 APPTAINERENV_WANDB_MODE=disabled APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_XDG_CACHE_HOME="$run/cache" APPTAINERENV_TORCH_HOME="$run/torch"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
printf 'A3 training %s, %s, %s\n' "$SLURM_JOB_ID" "$SLURMD_NODENAME" "$(date -u)"
srun apptainer exec --nv --bind "$DEST:$DEST:ro" --bind "$reader:$reader:ro" \
    --bind "$train:$train:ro" --bind "$run:$run" --pwd "$DEST" \
    "$PH_SIF" python -Bu train_selector.py --reader "$reader" --train "$train" --out "$run"
cd "$run"
sha256sum code.txt aggregate.json *.pt *.npz > receipts.sha256
echo "Receipts ready"
