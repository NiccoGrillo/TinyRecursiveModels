#!/usr/bin/env bash
#SBATCH --job-name=ph-depth
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --time=00:40:00
set -euo pipefail
umask 077
mode=$1
run="$PH_OUT/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm.txt"
export APPTAINERENV_PYTHONPATH="$PH_REPO:$PH_REPO/scripts"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
case "$mode" in
 bank) module=roll ;;
 fit) module=fit ;;
 live) module=live ;;
 *) module=score ;;
esac
srun apptainer exec --nv --bind "$PH_REPO:$PH_REPO:ro" --bind "$PH_DATA:$PH_DATA:ro" --bind "$PH_OUT:$PH_OUT" --pwd "$PH_REPO" "$PH_SIF" python -u -m "experiments.adaptive_depth.$module" --mode "$mode" --weights "$PH_DATA/ph-synth-13dec/step_16275" --config "$PH_DATA/ph-synth-13dec/all_config.yaml" --data "$PH_DATA/ph8-sudoku.npz" --fresh "$PH_DATA/ph-depth-13dec/test.npz" --out "$run" --fit "$PH_OUT/$PH_BANK"
