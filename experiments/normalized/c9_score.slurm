#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --mem=100G
#SBATCH --time=04:00:00
set -euo pipefail
umask 077
run="$ROOT/c9/jobs/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/allocation.txt"
cmp "$0" "$DEST/c9_score.slurm"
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
export APPTAINERENV_PYTORCH_KERNEL_CACHE_PATH="$run/kernels"
mkdir "$run/kernels"
reader="$ROOT/selector/jobs/9787808"
previous="$ROOT/c8/jobs/9851709"
(cd "$previous" && echo '155c77b7218ef6b20568c85e23dfd0fa81314125c862531db44c0624412e529d  receipts.sha256' | sha256sum --quiet -c - && sha256sum --quiet -c receipts.sha256)
originals=("$ROOT/solver/jobs/9772335" "$ROOT/solver/jobs/9772336" "$ROOT/solver/jobs/9772337")
(cd "$reader" && sha256sum --quiet -c receipts.sha256 && cmp code.txt "$DEST/training.txt")
IFS=: read -r -a ids <<< "$PARENT"
[[ ${#ids[@]} == 4 ]]
parents=()
binds=(--bind "$previous:$previous:ro")
for id in "${ids[@]}"; do
    [[ "$id" =~ ^[0-9]+$ ]]
    folder="$ROOT/c9/jobs/$id"
    (cd "$folder" && sha256sum --quiet -c receipts.sha256 && cmp code.txt "$DEST/fit.txt" && test -s done.json)
    parents+=("$folder")
    binds+=(--bind "$folder:$folder:ro")
done
echo "C9 scoring $PARENT at $(date -u)"
srun apptainer exec --nv --bind "$ROOT/solver:$ROOT/solver:ro" --bind "$ROOT/evaluate/data:$ROOT/evaluate/data:ro" \
    "${binds[@]}" --bind "$reader:$reader:ro" --bind "$DEST:$DEST:ro" --bind "$run:$run" --pwd "$DEST" \
    "$PH_SIF" python -Bu c9_score.py --out "$run" --test "$ROOT/evaluate/data/test.csv" \
    --parents "${parents[@]}" --previous "$previous" --originals "${originals[@]}" --reader "$reader"
cd "$run"
sha256sum code.txt aggregate.json sealed.json *.npz > receipts.sha256
sha256sum --quiet -c receipts.sha256
echo "C9 score receipts ready"
