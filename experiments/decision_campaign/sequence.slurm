#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=72G
#SBATCH --time=08:00:00
set -euo pipefail
umask 077
arm=$1
shift
[[ $arm =~ ^(paired|single|none)$ && $# == 6 ]]
test ! -f "$ROOT/data/test.csv"
top="$ROOT/jobs/$SLURM_JOB_ID"
mkdir "$top"
scontrol show job "$SLURM_JOB_ID" > "$top/slurm.txt"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cp "$DEST/hashes.txt" "$top/code.txt"
cp "$0" "$top/actual.slurm"
(cd "$ROOT/data" && sha256sum --quiet -c source.sha256)
export APPTAINERENV_PYTHONPATH="$ROOT/data/ebr"
export APPTAINERENV_OMP_NUM_THREADS=3
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export APPTAINERENV_WANDB_MODE=disabled
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
for expected in 17 53; do
    seed=$1 cache=$2 audit=$3
    shift 3
    [[ $seed == "$expected" && $cache =~ ^[0-9]+$ && $audit =~ ^[0-9]+$ ]]
    run="$top/$seed/$SLURM_JOB_ID"
    mkdir -p "$run"
    # Preserve the frozen entry point's sibling paths and numeric Slurm ID.
    ln -s "$ROOT/jobs/$cache" "$top/$seed/$cache"
    ln -s "$ROOT/jobs/$audit" "$top/$seed/$audit"
    export APPTAINERENV_TRITON_CACHE_DIR="$run/triton"
    echo "start seed=$seed arm=$arm cache=$cache audit=$audit" "$(date -u)"
    srun apptainer exec --nv --bind "$ROOT:$ROOT:ro" --bind "$run:$run" --pwd "$DEST" \
      "$PH_SIF" python -u pg.py "$ROOT/data" "$run" train "$seed" "$cache" "$audit" "$arm"
    test -s "$run/done.json"
    echo "finished seed=$seed arm=$arm" "$(date -u)"
done
