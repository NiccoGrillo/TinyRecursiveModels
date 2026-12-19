#!/usr/bin/env bash
#SBATCH --job-name=ph-dual
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --time=02:00:00
set -euo pipefail
umask 077
module=$1
mode=$2
case "$module" in evaluate) ;; *) exit 2 ;; esac
run="$PH_OUT/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm.txt"
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_PH_FITS="$PH_FITS"
export APPTAINERENV_PH_OLD="$PH_OLD"
export APPTAINERENV_PYTHONPATH="$PH_REPO:$PH_REPO/scripts"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
srun apptainer exec --nv --bind "$PH_OLD:$PH_OLD:ro" --bind "$PH_REPO:$PH_REPO:ro" --bind "$PH_DATA:$PH_DATA:ro" \
  --bind "$PH_FITS:$PH_FITS:ro" --bind "$run:$run" --pwd "$PH_REPO" "$PH_SIF" \
  python -u -m "experiments.dual_retry.$module" --mode "$mode" \
  --weights "$PH_DATA/ph-synth-13dec/step_16275" --config "$PH_DATA/ph-synth-13dec/all_config.yaml" \
  --data "$PH_DATA/ph8-sudoku.npz" --fresh "$PH_FRESH" --out "$run"
