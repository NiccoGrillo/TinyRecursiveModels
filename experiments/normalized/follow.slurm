#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --mem=100G
#SBATCH --time=05:00:00
set -euo pipefail
umask 077
run="$ROOT/$MODE/jobs/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/allocation.txt"
cmp "$0" "$DEST/follow.slurm"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cp "$DEST/hashes.txt" "$run/code.txt"
(cd "$ROOT/solver/data" && sha256sum --quiet -c source.sha256)
cmp "$DEST/inputs.txt" "$ROOT/solver/data/source.sha256"
test ! -e "$ROOT/solver/data/test.csv"
test ! -e "$ROOT/reader/data/test.csv"
export APPTAINERENV_PYTHONPATH="$ROOT/solver/data/ebr:$ROOT/solver/data/vendor"
export APPTAINERENV_OMP_NUM_THREADS=3 APPTAINERENV_OPENBLAS_NUM_THREADS=1 APPTAINERENV_MKL_NUM_THREADS=1
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1 APPTAINERENV_WANDB_MODE=disabled APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_EBR_FUSED_ATTN_IMPL=triton APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_TRITON_CACHE_DIR="$run/triton" APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="$run/inductor"
export APPTAINERENV_XDG_CACHE_HOME="$run/cache" APPTAINERENV_TORCH_HOME="$run/torch"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
args=(--mode "$MODE" --out "$run")
if [[ "$MODE" == "evaluate" ]]; then
    args+=(--test "$ROOT/evaluate/data/test.csv")
else
    test "$MODE" = reader
fi
args+=(--jobs)
IFS=: read -ra parents <<< "$FITS"
for id in "${parents[@]}"; do
    (cd "$ROOT/solver/jobs/$id" && sha256sum --quiet -c receipts.sha256)
    args+=("$ROOT/solver/jobs/$id")
done
printf 'Downstream job %s, parents %s, %s, %s\n' "$MODE" "$FITS" "$SLURMD_NODENAME" "$(date -u)"
srun apptainer exec --nv --bind "$ROOT/solver:$ROOT/solver:ro" \
    --bind "$ROOT/$MODE:$ROOT/$MODE:ro" --bind "$run:$run" --pwd "$DEST" \
    "$PH_SIF" python -Bu follow.py "${args[@]}"
cd "$run"
sha256sum code.txt sources.json aggregate.json > receipts.sha256
echo "Receipts ready"
