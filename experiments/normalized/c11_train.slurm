#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --mem=100G
#SBATCH --time=09:00:00
set -euo pipefail
umask 077
run="$ROOT/c11/jobs/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/allocation.txt"
cmp "$0" "$DEST/c11_train.slurm"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cp "$DEST/hashes.txt" "$run/code.txt"
(cd "$ROOT/c7/data" && sha256sum --quiet -c source.sha256)
cmp "$DEST/inputs.txt" "$ROOT/c7/data/source.sha256"
export APPTAINERENV_PYTHONPATH="$ROOT/c7/data/ebr:$ROOT/c7/data/vendor"
export APPTAINERENV_OMP_NUM_THREADS=3 APPTAINERENV_OPENBLAS_NUM_THREADS=1 APPTAINERENV_MKL_NUM_THREADS=1
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1 APPTAINERENV_WANDB_MODE=disabled APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_EBR_FUSED_ATTN_IMPL=triton APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_TRITON_CACHE_DIR="$run/triton" APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="$run/inductor"
export APPTAINERENV_XDG_CACHE_HOME="$run/cache" APPTAINERENV_TORCH_HOME="$run/torch"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
test ! -e "$ROOT/c7/data/test.csv"
test ! -e "$ROOT/c7/data/test"
export APPTAINERENV_PYTORCH_KERNEL_CACHE_PATH="$run/kernels"
mkdir "$run/kernels"
teachers=(9834158 9834255 9834261 9834265)
binds=()
for job in "${teachers[@]}"; do
    folder="$ROOT/c7/jobs/$job"
    (cd "$folder" && cmp code.txt "$DEST/fold1.sha256" && sha256sum --quiet -c receipts.sha256)
    binds+=(--bind "$folder:$folder:ro")
done
extra=()
if [[ "$PRIOR" != none ]];then
    [[ "$PRIOR" =~ ^[0-9]+$ ]]
    cmp "$run/code.txt" "$ROOT/c11/jobs/$PRIOR/code.txt"
    binds+=(--bind "$ROOT/c11/jobs/$PRIOR:$ROOT/c11/jobs/$PRIOR:ro")
    extra+=(--prior "$ROOT/c11/jobs/$PRIOR")
fi
deadline=$(( ${SLURM_JOB_END_TIME:-$(($(date +%s)+32000))} - 540 ))
printf 'C11 %s, %s at %s\n' "$ARM" "$SLURMD_NODENAME" "$(date -u)"
srun apptainer exec --nv --bind "$ROOT/c7/data:$ROOT/c7/data:ro" \
    "${binds[@]}" --bind "$DEST:$DEST:ro" --bind "$run:$run" --pwd "$DEST" \
    "$PH_SIF" python -Bu c11_train.py --arm "$ARM" --root "$ROOT/c7" --out "$run" \
    --deadline "$deadline" "${extra[@]}"
cd "$run"
sha256sum code.txt config.json audit.json trace.json progress.json saved.json resume.pt final.pt done.json > receipts.sha256
sha256sum --quiet -c receipts.sha256
echo "C11 fit receipts ready"
