#!/usr/bin/env bash
#SBATCH --job-name=ph8b-frontier
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --time=00:15:00
set -euo pipefail
mode=$1; task=${mode%%-*}; arm=${mode#*-}
run="$PH_OUT/$SLURM_JOB_ID"; mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm.txt"
export APPTAINERENV_PYTHONPATH="$PH_REPO:$PH_REPO/scripts"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
weights="$PH_ARCHIVE/checkpoint/checkpoint.pt"
base=$(dirname "$PH_OUT")/worlds-5dfa1a0-sudoku-communicate
peer="$base/$(cat "$base/submission.txt")/seed-17.pt"
srun apptainer exec --nv --bind "$base:$base:ro" --bind "$PH_REPO:$PH_REPO:ro" --bind "$PH_ARCHIVE:$PH_ARCHIVE:ro" --bind "$PH_OUT:$PH_OUT" --bind "$PH_DATA:$PH_DATA:ro" --pwd "$PH_REPO" "$PH_SIF" python -m experiments.parallel_hypotheses_learned.latency_frontier --ck "$peer" --fresh "$PH_DATA/ph8b-fresh.npz" --weights "$weights" --config "$PH_ARCHIVE/checkpoint/all_config.yaml" --out "$run"
