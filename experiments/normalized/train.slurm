#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --mem=100G
#SBATCH --time=09:00:00
set -euo pipefail
umask 077
run="$ROOT/jobs/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/allocation.txt"
cp "$0" "$run/actual.slurm"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cmp "$0" "$DEST/train.slurm"
cp "$DEST/hashes.txt" "$run/code.txt"
(cd "$ROOT/data" && sha256sum --quiet -c source.sha256)
cp "$ROOT/data/source.sha256" "$run/inputs.txt"
test ! -e "$ROOT/data/test.csv"
test ! -e "$ROOT/data/test"
export APPTAINERENV_PYTHONPATH="$ROOT/data/ebr:$ROOT/data/vendor"
export APPTAINERENV_OMP_NUM_THREADS=3 APPTAINERENV_OPENBLAS_NUM_THREADS=1 APPTAINERENV_MKL_NUM_THREADS=1
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1 APPTAINERENV_WANDB_MODE=disabled APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_EBR_FUSED_ATTN_IMPL=triton APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_TRITON_CACHE_DIR="$run/triton" APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="$run/inductor"
export APPTAINERENV_XDG_CACHE_HOME="$run/cache" APPTAINERENV_TORCH_HOME="$run/torch"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
args=(--train "$ROOT/data/train.csv" --out "$run" --seed "$SEED" --seconds 31500)
if [[ "$PRIOR" != "none" ]]; then
    cmp "$run/inputs.txt" "$ROOT/jobs/$PRIOR/inputs.txt"
    cmp "$run/code.txt" "$ROOT/jobs/$PRIOR/code.txt"
    args+=(--resume "$ROOT/jobs/$PRIOR/resume.pt")
fi
printf 'Normalized EBR seed %s, previous %s, %s, %s\n' "$SEED" "$PRIOR" "$SLURMD_NODENAME" "$(date -u)"
srun apptainer exec --nv --bind "$ROOT:$ROOT:ro" --bind "$run:$run" --pwd "$DEST" \
    "$PH_SIF" python -u solver.py "${args[@]}"
cd "$run"
receipts=(frozen.json status.json metrics.jsonl code.txt actual.slurm inputs.txt)
for f in "${receipts[@]}"; do test -s "$f"; done
if [[ -f solver.pth ]]; then receipts+=(solver.pth); else test -s resume.pt; fi
if [[ -f resume.pt ]]; then receipts+=(resume.pt); fi
sha256sum "${receipts[@]}" > receipts.sha256
echo "Receipts ready"
