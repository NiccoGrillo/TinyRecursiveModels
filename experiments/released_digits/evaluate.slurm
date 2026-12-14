#!/usr/bin/env bash
#SBATCH --job-name=ph-bind-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --time=00:20:00
set -euo pipefail
umask 077
mode=$1
run="$PH_OUT/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm.txt"
export APPTAINERENV_PYTHONPATH="$PH_REPO:$PH_REPO/scripts"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
export APPTAINERENV_NINE_TEST="${NINE_TEST:-0}"
export APPTAINERENV_NINE_BANKS="$NINE_BANKS"
export APPTAINERENV_NINE_FITS="$NINE_FITS"
module=evaluate
srun apptainer exec --nv --bind "$PH_REPO:$PH_REPO:ro" --bind "$PH_DATA:$PH_DATA:ro" --bind "$PH_OUT:$PH_OUT" --pwd "$PH_REPO" "$PH_SIF" python -u -m "experiments.released_digits.$module" --mode "$mode" --weights "$PH_DATA/ph-synth-13dec/step_16275" --config "$PH_DATA/ph-synth-13dec/all_config.yaml" --data "$PH_DATA/ph8-sudoku.npz" --fresh "$PH_DATA/ph-nine-14dec/audit.npz" --out "$run"
