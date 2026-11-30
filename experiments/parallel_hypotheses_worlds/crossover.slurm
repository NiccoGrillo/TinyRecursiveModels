#!/usr/bin/env bash
#SBATCH --job-name=ph-crossover
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --time=00:20:00
set -euo pipefail
: "${PH_REPO:?}" "${PH_ARCHIVE:?}" "${PH_OUT:?}" "${PH_DATA:?}" "${PH_SIF:?}"
run="$PH_OUT/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm.txt"
d=experiments/parallel_hypotheses_worlds
export APPTAINERENV_PYTHONPATH="$PH_REPO:$PH_REPO/scripts:$PH_REPO/$d"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
options=(--nv --bind "$PH_REPO:$PH_REPO:ro" --bind "$PH_ARCHIVE:$PH_ARCHIVE:ro" --bind "$PH_OUT:$PH_OUT" --bind "$PH_DATA:$PH_DATA:ro" --pwd "$PH_REPO")
args=(--weights "$PH_ARCHIVE/checkpoint/checkpoint.pt" --config "$PH_ARCHIVE/checkpoint/all_config.yaml" --data "$PH_DATA/new-worlds-private.json" --manifest "$d/new-manifest.json")
srun apptainer exec "${options[@]}" "$PH_SIF" python "$d/crossover.py" "${args[@]}" --out "$run/result.json"
