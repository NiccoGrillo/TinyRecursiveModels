#!/usr/bin/env bash
#SBATCH --job-name=ph-release
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --time=01:15:00
set -euo pipefail
run="$PH_OUT/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm.txt"
d=experiments/parallel_hypotheses_guided
export APPTAINERENV_PYTHONPATH="$PH_REPO/scripts:$PH_REPO"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
family=${1%-*}
shard=${1##*-}
mkdir "$run/release"
tar -xf "$PH_DATA/$family-release.tar" -C "$run/release"
args=(--weights "$PH_DATA/infiloop-model.pt")
if [[ $family == fprm ]]; then args=(--weights "$PH_DATA/fprm-step78120.pt" --config "$PH_DATA/fprm-config.yaml"); fi
srun apptainer exec --nv --bind "$PH_REPO:$PH_REPO:ro" --bind "$PH_OUT:$PH_OUT" --bind "$PH_DATA:$PH_DATA:ro" --pwd "$PH_REPO" "$PH_SIF" python "$d/capability.py" \
 --data "$PH_DATA/ph6-private.json" --release "$run/release" --family "$family" --shard "$shard" "${args[@]}" --out "$run/result.json"
