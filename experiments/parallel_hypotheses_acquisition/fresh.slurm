#!/usr/bin/env bash
#SBATCH --job-name=ph-acquisition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --time=00:12:00
set -euo pipefail
: "${PH_REPO:?}" "${PH_ARCHIVE:?}" "${PH_OUT:?}" "${PH_DATA:?}" "${PH_SIF:?}"
run="$PH_OUT/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm.txt"
export APPTAINERENV_PYTHONPATH="$PH_REPO:$PH_REPO/scripts"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
srun apptainer exec --nv --bind "$PH_REPO:$PH_REPO:ro" --bind "$PH_ARCHIVE:$PH_ARCHIVE:ro" --bind "$PH_OUT:$PH_OUT" --bind "$PH_DATA:$PH_DATA:ro" --pwd "$PH_REPO" "$PH_SIF" python -m experiments.parallel_hypotheses_acquisition.fresh \
    --weights "$PH_ARCHIVE/checkpoint/checkpoint.pt" --config "$PH_ARCHIVE/checkpoint/all_config.yaml" \
    --data "$PH_DATA/new-worlds-private.json" --heads "$PH_DATA/acq-frozen-heads.pt" --training "$PH_DATA/training-worlds-private.json" --run "$run"
