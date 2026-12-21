#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=72G
#SBATCH --time=04:00:00
set -euo pipefail
umask 077
run="$ROOT/jobs/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm.txt"
cp "$0" "$run/actual.slurm"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cp "$DEST/hashes.txt" "$run/code.txt"
(cd "$ROOT/data" && sha256sum --quiet -c source.sha256)
(cd "$ROOT" && sha256sum --quiet -c readers.sha256)
export APPTAINERENV_PYTHONPATH="$ROOT/data/ebr"
export APPTAINERENV_OMP_NUM_THREADS=3 APPTAINERENV_OPENBLAS_NUM_THREADS=1 APPTAINERENV_MKL_NUM_THREADS=1
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1 APPTAINERENV_WANDB_MODE=disabled
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID" APPTAINERENV_TRITON_CACHE_DIR="$run/triton"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
srun apptainer exec --nv --bind "$ROOT:$ROOT:ro" --bind "$run:$run" --pwd "$DEST" \
    "$PH_SIF" python -u native.py "$ROOT" "$run"
test -s "$run/confidence_seals.json"
for key in 17 53 released17 released53; do
    test -s "$run/$key/score.json"
    test -s "$run/$key/confidence.json"
    test -s "$run/$key/confidence.npz"
done
