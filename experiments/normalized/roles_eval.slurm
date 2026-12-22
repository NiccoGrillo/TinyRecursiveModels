#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --mem=80G
#SBATCH --time=02:00:00
set -euo pipefail
umask 077
[[ "$PARENT" =~ ^[0-9]+$ ]]
parent="$ROOT/c7/jobs/$PARENT"
run="$ROOT/c7eval/jobs/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/allocation.txt"
cmp "$0" "$DEST/roles_eval.slurm"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cp "$DEST/hashes.txt" "$run/code.txt"
(cd "$ROOT/solver/data" && sha256sum --quiet -c source.sha256)
cmp "$DEST/inputs.txt" "$ROOT/solver/data/source.sha256"
echo "$DIGEST  $FIT/aggregate.json" | sha256sum --quiet -c -
echo "5120d52088fb3f8036e62e90103808a79ba58847d8601f9451f40991b0903a62  $ROOT/evaluate/data/test.csv" | sha256sum --quiet -c -
(cd "$FIT" && sha256sum --quiet -c receipts.sha256 && cmp code.txt "$DEST/training.txt")
(cd "$parent" && cmp code.txt "$DEST/roles.sha256" && sha256sum --quiet -c receipts.sha256 && test -s done.json && test -s final.pt)
export APPTAINERENV_PYTHONPATH="$ROOT/solver/data/ebr:$ROOT/solver/data/vendor"
export APPTAINERENV_OMP_NUM_THREADS=3 APPTAINERENV_OPENBLAS_NUM_THREADS=1 APPTAINERENV_MKL_NUM_THREADS=1
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1 APPTAINERENV_WANDB_MODE=disabled APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_EBR_FUSED_ATTN_IMPL=triton APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_TRITON_CACHE_DIR="$run/triton" APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="$run/inductor"
export APPTAINERENV_XDG_CACHE_HOME="$run/cache" APPTAINERENV_TORCH_HOME="$run/torch"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
printf 'C7 role correction %s, %s, %s\n' "$SLURM_JOB_ID" "$SLURMD_NODENAME" "$(date -u)"
srun apptainer exec --nv --bind "$ROOT/solver:$ROOT/solver:ro" --bind "$FIT:$FIT:ro" --bind "$parent:$parent:ro" \
    --bind "$ROOT/evaluate/data:$ROOT/evaluate/data:ro" --bind "$DEST:$DEST:ro" --bind "$run:$run" \
    --pwd "$DEST" "$PH_SIF" python -Bu roles_eval.py --parent "$parent" --fit "$FIT" --digest "$DIGEST" \
    --test "$ROOT/evaluate/data/test.csv" --out "$run" \
    --solvers "$ROOT/solver/jobs/9772335" "$ROOT/solver/jobs/9772336" "$ROOT/solver/jobs/9772337"
cd "$run"
sha256sum code.txt aggregate.json sealed.json *.npz > receipts.sha256
echo "Receipts ready"
