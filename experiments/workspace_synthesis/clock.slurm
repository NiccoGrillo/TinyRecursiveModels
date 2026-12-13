#!/usr/bin/env bash
#SBATCH --job-name=ph-live-clock
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --time=00:15:00
set -euo pipefail
umask 077
arm=$1
run="$PH_OUT/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm.txt"
export APPTAINERENV_PYTHONPATH="$PH_REPO:$PH_REPO/scripts"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
module=experiments.workspace_synthesis.clock
if [[ $arm == bank ]]; then module=experiments.workspace_synthesis.bank; fi
srun apptainer exec --nv --bind "$PH_REPO:$PH_REPO:ro" --bind "$PH_DATA:$PH_DATA:ro" --bind "$PH_OUT:$PH_OUT" --pwd "$PH_REPO" "$PH_SIF" python -u -m "$module" --arm "$arm" --device cuda --batch 32 --weights "$PH_DATA/ph-synth-13dec/step_16275" --config "$PH_DATA/ph-synth-13dec/all_config.yaml" --data "$PH_DATA/ph8-sudoku.npz" --fresh "$PH_DATA/ph-synth-13dec/fresh.npz" --out "$run" --bank "$PH_OUT/$PH_BANK"
