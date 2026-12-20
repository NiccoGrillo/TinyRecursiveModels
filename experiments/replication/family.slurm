#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=72G
#SBATCH --time=06:00:00
set -euo pipefail
umask 077
run="$ROOT/jobs/$SLURM_JOB_ID"
mkdir "$run"
scontrol show job "$SLURM_JOB_ID" > "$run/slurm.txt"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cp "$DEST/hashes.txt" "$run/code.txt"
(cd "$ROOT/data" && sha256sum --quiet -c source.sha256)
export APPTAINERENV_PYTHONPATH="$DEST:$ROOT/data"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_OMP_NUM_THREADS=3 APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export APPTAINERENV_TRITON_CACHE_DIR="$run/triton" APPTAINERENV_WANDB_MODE=disabled
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
bind=(--bind "$DEST:$DEST:ro" --bind "$ROOT/data:$ROOT/data:ro"
      --bind "$FIT:$FIT:ro" --bind "$run:$run")
if [[ $1 == preflight ]]; then
    set -- preflight "$run" "$ROOT/data" "$FIT" "$ROOT/data/dev.csv"
else
    (cd "$ROOT/test" && sha256sum --quiet -c source.sha256)
    audit="$ROOT/jobs/$2"
    bind+=(--bind "$ROOT/test:$ROOT/test:ro" --bind "$audit:$audit:ro")
    set -- evaluate "$run" "$ROOT/data" "$FIT" "$ROOT/test/test.csv" "$ROOT/test/fresh.json" "$audit" "$3"
fi
srun apptainer exec --nv "${bind[@]}" --pwd "$DEST" "$PH_SIF" python -u transfer.py "$@"
# Separate CPU-only analysis of a previously scored EBR archive after the
# preflight process exits. No old predictions are used in the FPRM process.
if [[ $1 == preflight ]]; then
    test -s "$run/preflight.json"
    unset APPTAINERENV_PYTHONPATH
    mkdir "$run/opportunity"
    srun apptainer exec --bind "$DEST:$DEST:ro" --bind "$ARCHIVE:$ARCHIVE:ro" \
      --bind "$run/opportunity:$run/opportunity" --pwd "$DEST" "$PH_SIF" \
      python -u opportunity.py "$ARCHIVE" "$run/opportunity"
    test -s "$run/opportunity/summary.json"
else
    test -s "$run/score.json"
fi
