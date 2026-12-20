#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=72G
#SBATCH --time=09:00:00
set -euo pipefail
umask 077
run="$ROOT/jobs/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm.txt"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cp "$DEST/hashes.txt" "$run/code.txt"
(cd "$PG/data" && sha256sum --quiet -c source.sha256)
test ! -f "$PG/data/test.csv"
(cd "$ROOT" && sha256sum --quiet -c readers.sha256)
task=$1
seed=$2
cache="$PG/jobs/$3"
shift 3
test -s "$cache/done.json"
export APPTAINERENV_PYTHONPATH="$PG/data/ebr"
export APPTAINERENV_OMP_NUM_THREADS=3 APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID" APPTAINERENV_WANDB_MODE=disabled
export APPTAINERENV_TRITON_CACHE_DIR="$run/triton"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
srun apptainer exec --nv --bind "$ROOT:$ROOT:ro" --bind "$run:$run" \
   --bind "$PG/data:$PG/data:ro" --bind "$PG/jobs/9702898:$PG/jobs/9702898:ro" \
   --bind "$PG/jobs/9702899:$PG/jobs/9702899:ro" --pwd "$DEST" "$PH_SIF" \
   python -u revise.py "$PG/data" "$run" "$cache" "$ROOT/readers" "$task" "$seed" "$@"
if [[ $task == audit ]]; then test -s "$run/audit.json"
else test -s "$run/done.json"
fi
