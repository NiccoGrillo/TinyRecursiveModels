#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --mem=100G
#SBATCH --time=09:00:00
set -euo pipefail
umask 077
run="$ROOT/c10/jobs/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/allocation.txt"
cmp "$0" "$DEST/c10_train.slurm"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cp "$DEST/hashes.txt" "$run/code.txt"
(cd "$ROOT/solver/data" && sha256sum --quiet -c source.sha256)
cmp "$DEST/inputs.txt" "$ROOT/solver/data/source.sha256"
export APPTAINERENV_PYTHONPATH="$ROOT/solver/data/ebr:$ROOT/solver/data/vendor"
export APPTAINERENV_OMP_NUM_THREADS=3 APPTAINERENV_OPENBLAS_NUM_THREADS=1 APPTAINERENV_MKL_NUM_THREADS=1
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1 APPTAINERENV_WANDB_MODE=disabled APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_EBR_FUSED_ATTN_IMPL=triton APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_TRITON_CACHE_DIR="$run/triton" APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="$run/inductor"
export APPTAINERENV_XDG_CACHE_HOME="$run/cache" APPTAINERENV_TORCH_HOME="$run/torch"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
test ! -e "$ROOT/solver/data/test.csv"
test ! -e "$ROOT/solver/data/test"
export APPTAINERENV_PYTORCH_KERNEL_CACHE_PATH="$run/kernels"
mkdir "$run/kernels"
printf 'C10 %s, %s at %s\n' "$ARM" "$SLURMD_NODENAME" "$(date -u)"
srun apptainer exec --nv --bind "$ROOT/solver/data:$ROOT/solver/data:ro" \
    --bind "$ROOT/solver/jobs/9772335:$ROOT/solver/jobs/9772335:ro" \
    --bind "$DEST:$DEST:ro" --bind "$run:$run" --pwd "$DEST" \
    "$PH_SIF" python -Bu c10_train.py --arm "$ARM" --train "$ROOT/solver/data/train.csv" --anchor "$ROOT/solver/jobs/9772335" --out "$run"
cd "$run"
receipts=(code.txt c10.json gradients.json metrics.jsonl progress.json checkpoints.json gen-*.pt optimizer.pt done.json)
sha256sum "${receipts[@]}" > receipts.sha256
sha256sum --quiet -c receipts.sha256
test -s done.json
echo "C10 receipts ready"
