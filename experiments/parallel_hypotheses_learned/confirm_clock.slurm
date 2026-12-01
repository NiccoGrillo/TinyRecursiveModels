#!/usr/bin/env bash
#SBATCH --job-name=ph8c-confirm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --time=00:30:00
set -euo pipefail
mode=$1; task=${mode%%-*}; arm=${mode#*-}
run="$PH_OUT/$SLURM_JOB_ID"; mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm.txt"
export APPTAINERENV_PYTHONPATH="$PH_REPO:$PH_REPO/scripts"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
weights="$PH_ARCHIVE/checkpoint/checkpoint.pt"
base=$(dirname "$PH_OUT")
srun apptainer exec --nv --bind "$base:$base:ro" --bind "$PH_REPO:$PH_REPO:ro" --bind "$PH_ARCHIVE:$PH_ARCHIVE:ro" --bind "$PH_OUT:$PH_OUT" --bind "$PH_DATA:$PH_DATA:ro" --pwd "$PH_REPO" "$PH_SIF" python -m experiments.parallel_hypotheses_learned.confirm_clock --runs "$base" --fresh "$PH_DATA/ph8c-clock.npz" --weights "$weights" --config "$PH_ARCHIVE/checkpoint/all_config.yaml" --out "$run"
