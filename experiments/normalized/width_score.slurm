#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --mem=100G
#SBATCH --time=04:00:00
set -euo pipefail
umask 077
run="$ROOT/width/jobs/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/allocation.txt"
cmp "$0" "$DEST/width_score.slurm"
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
IFS=: read -r -a ids <<< "$PARENT"
[[ ${#ids[@]} == 3 ]]
parents=()
binds=()
for id in "${ids[@]}"; do
    [[ "$id" =~ ^[0-9]+$ ]]
    folder="$ROOT/width/jobs/$id"
    (cd "$folder" && sha256sum --quiet -c receipts.sha256 && sha256sum --quiet -c trained.sha256 && cmp code.txt "$DEST/fit.txt")
    parents+=("$folder")
    binds+=(--bind "$folder:$folder:ro")
done
echo "W1 scoring $PARENT at $(date -u)"
srun apptainer exec --nv --bind "$ROOT/solver:$ROOT/solver:ro" --bind "$ROOT/evaluate/data:$ROOT/evaluate/data:ro" \
    "${binds[@]}" --bind "$DEST:$DEST:ro" --bind "$run:$run" --pwd "$DEST" \
    "$PH_SIF" python -Bu width_score.py --out "$run" --test "$ROOT/evaluate/data/test.csv" \
    --parents "${parents[@]}" --solvers "$ROOT/solver/jobs/9772335" "$ROOT/solver/jobs/9772336" "$ROOT/solver/jobs/9772337"
cd "$run"
sha256sum code.txt aggregate.json sealed.json timing.json outcomes.npz grade-{0,1,2}.npz decisions-*.npz > receipts.sha256
sha256sum --quiet -c receipts.sha256
echo "Receipts ready"
