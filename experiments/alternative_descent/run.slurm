#!/usr/bin/env bash
#SBATCH --job-name=ph-ebr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --time=00:20:00
set -euo pipefail
umask 077
case "$1" in check|audit|fit|predict) ;; *) exit 2 ;; esac
run="$ROOT/jobs/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm.txt"
(cd "$DEST" && sha256sum *.py *.md run.slurm) > "$run/source.sha256"
export APPTAINERENV_PYTHONPATH="$ROOT/data/ebr:$ROOT/data/packages"
export APPTAINERENV_OMP_NUM_THREADS=3
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export APPTAINERENV_TRITON_CACHE_DIR="$run/triton"
export APPTAINERENV_WANDB_MODE=disabled
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
mode=$1
shift
srun apptainer exec --nv --bind "$ROOT:$ROOT:ro" --bind "$run:$run" --pwd "$DEST" "$PH_SIF" \
    python -u "$mode.py" "$ROOT/data" "$run" "$@"
