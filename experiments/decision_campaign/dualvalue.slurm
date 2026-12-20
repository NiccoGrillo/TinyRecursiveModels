#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --time=08:00:00
set -euo pipefail
umask 077
top="$ROOT/jobs/$SLURM_JOB_ID"
mkdir "$top"
scontrol show job "$SLURM_JOB_ID" > "$top/slurm.txt"
cp "$0" "$top/actual.slurm"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cp "$DEST/hashes.txt" "$top/code.txt"
(cd "$ROOT/data" && sha256sum --quiet -c source.sha256)
(cd "$ROOT" && sha256sum --quiet -c readers.sha256)
export APPTAINERENV_PYTHONPATH="$ROOT/data/ebr"
export APPTAINERENV_OMP_NUM_THREADS=3
export APPTAINERENV_OPENBLAS_NUM_THREADS=1
export APPTAINERENV_MKL_NUM_THREADS=1
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_WANDB_MODE=disabled
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
for seed in 17 53; do
    run="$top/$seed/$SLURM_JOB_ID"
    mkdir -p "$run"
    export APPTAINERENV_TRITON_CACHE_DIR="$run/triton"
    echo "start seed=$seed" "$(date -u)"
    srun apptainer exec --nv --bind "$ROOT:$ROOT:ro" --bind "$run:$run" --pwd "$DEST" "$PH_SIF" \
      python -u value.py "$ROOT" "$run" "$seed"
    test -s "$run/score.json"
    echo "finished seed=$seed" "$(date -u)"
done
