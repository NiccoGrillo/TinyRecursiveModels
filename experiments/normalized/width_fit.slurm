#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --mem=100G
#SBATCH --time=09:00:00
set -euo pipefail
umask 077
run="$ROOT/width/jobs/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/allocation.txt"
cmp "$0" "$DEST/width_fit.slurm"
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
reader="$ROOT/reader/jobs/9774300"
fit="$ROOT/solver/jobs/$PARENT"
(cd "$reader" && sha256sum --quiet -c receipts.sha256)
test ! -e "$ROOT/solver/data/test.csv"
test ! -e "$ROOT/solver/data/test"
printf 'Width reader %s from %s at %s\n' "$SEED" "$PARENT" "$(date -u)"
srun apptainer exec --nv --bind "$ROOT/solver:$ROOT/solver:ro" --bind "$reader:$reader:ro" \
    --bind "$DEST:$DEST:ro" --bind "$run:$run" --pwd "$DEST" \
    "$PH_SIF" python -Bu width_train.py --reader "$reader" --fit "$fit" --seed "$SEED" --out "$run"
(cd "$run" && sha256sum code.txt done.json final.pt > trained.sha256)
echo "5120d52088fb3f8036e62e90103808a79ba58847d8601f9451f40991b0903a62  $ROOT/evaluate/data/test.csv" | sha256sum --quiet -c -
mkdir "$run/bank"
printf 'Width generation %s at %s\n' "$SEED" "$(date -u)"
srun apptainer exec --nv --bind "$ROOT/solver:$ROOT/solver:ro" --bind "$ROOT/evaluate/data:$ROOT/evaluate/data:ro" \
    --bind "$DEST:$DEST:ro" --bind "$run:$run" --pwd "$DEST" \
    "$PH_SIF" python -Bu width_bank.py --seed "$SEED" --fit "$fit" --test "$ROOT/evaluate/data/test.csv" --out "$run/bank"
cd "$run"
sha256sum --quiet -c trained.sha256
sha256sum code.txt done.json final.pt trained.sha256 bank/sealed.json bank/panel-{0,1,2}.npz > receipts.sha256
echo "Receipts ready"
