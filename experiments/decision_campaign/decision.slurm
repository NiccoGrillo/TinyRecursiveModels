#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --time=02:00:00
set -euo pipefail
umask 077
run="$ROOT/jobs/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm.txt"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cp "$DEST/hashes.txt" "$run/code.txt"
(cd "$ROOT/data" && sha256sum --quiet -c source.sha256)
export APPTAINERENV_PYTHONPATH="$ROOT/data/ebr"
export APPTAINERENV_OMP_NUM_THREADS=3
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export APPTAINERENV_TRITON_CACHE_DIR="$run/triton"
export APPTAINERENV_WANDB_MODE=disabled
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
case "$1" in
  live) shift; test -s "$ROOT/data/test.csv"; set -- live.py "$ROOT/data" "$run" "$@" ;;
  cache|audit|train) test ! -f "$ROOT/data/test.csv"; set -- pg.py "$ROOT/data" "$run" "$@" ;;
  *) exit 2 ;;
esac
srun apptainer exec --nv --bind "$ROOT:$ROOT:ro" --bind "$run:$run" --pwd "$DEST" "$PH_SIF" python -u "$@"
