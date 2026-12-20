#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=72G
#SBATCH --time=06:00:00
set -euo pipefail
umask 077
top="$ROOT/jobs/$SLURM_JOB_ID"
mkdir "$top"
scontrol show job "$SLURM_JOB_ID" > "$top/slurm.txt"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cp "$DEST/hashes.txt" "$top/code.txt"
export APPTAINERENV_OMP_NUM_THREADS=3 APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID" APPTAINERENV_WANDB_MODE=disabled
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
failure=0
# Different mounts and processes for fits, held-out scoring and the independent task.
if [[ $1 == both || $1 == maze ]]; then
    train="$top/train/$SLURM_JOB_ID"
    score="$top/score/$SLURM_JOB_ID"
    mkdir -p "$train" "$score"
    T="$ROOT/training"
    S="$ROOT/scoring"
    (cd "$T" && sha256sum --quiet -c bank.sha256 && sha256sum --quiet -c readers.sha256)
    export APPTAINERENV_PYTHONPATH="$DEST/maze"
    echo "start Maze training" "$(date -u)"
    if srun apptainer exec --nv --bind "$DEST:$DEST:ro" --bind "$T:$T:ro" --bind "$train:$train" \
      --pwd "$DEST/maze" "$PH_SIF" python -u challenge.py train "$train" "$T/bank/9673365" "$T/readers/9682669" && test -s "$train/done.json"; then
        (cd "$S" && sha256sum --quiet -c source.sha256 && sha256sum --quiet -c readers.sha256)
        echo "start frozen Maze scoring" "$(date -u)"
        srun apptainer exec --nv --bind "$DEST:$DEST:ro" --bind "$S:$S:ro" --bind "$train:$train:ro" \
          --bind "$score:$score" --pwd "$DEST/maze" "$PH_SIF" python -u challenge.py score "$score" \
          "$train" "$S/readers/9682669" "$S/test.csv" "$S/shards"/{9685004,9685343,9685349,9685353} || failure=1
        test -s "$score/score.json" || failure=1
    else
        failure=1
    fi
fi
if [[ $1 == both || $1 == sudoku ]]; then
    grid="$top/sudoku"
    mkdir "$grid"
    (cd "$SUDOKU/data" && sha256sum --quiet -c source.sha256)
    export APPTAINERENV_PYTHONPATH="$DEST/grid"
    echo "start independent Sudoku" "$(date -u)"
    srun apptainer exec --nv --bind "$DEST:$DEST:ro" --bind "$SUDOKU/data:$SUDOKU/data:ro" \
      --bind "$grid:$grid" --pwd "$DEST/grid" "$PH_SIF" python -u -m experiments.branch_controls.run \
      "$SUDOKU/data" "$grid" || failure=1
    test -s "$grid/done.json" || failure=1
fi
echo "end replication" "$failure" "$(date -u)"
exit "$failure"
