#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=72G
#SBATCH --time=01:00:00
set -euo pipefail
umask 077
seed=$1
cache="$PG/jobs/$2"
[[ ($seed == 17 && $2 == 9702898) || ($seed == 53 && $2 == 9702899) ]]
job="$SLURM_JOB_ID"
top="$ROOT/jobs/$job"
mkdir "$top"
scontrol show job "$job" > "$top/slurm.txt"
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
cp "$DEST/hashes.txt" "$top/code.txt"
(cd "$PG/data" && sha256sum --quiet -c source.sha256)
test ! -e "$PG/data/test.csv"
test ! -e "$ROOT/data/test.csv"
(cd "$ROOT" && sha256sum --quiet -c readers.sha256)
export APPTAINERENV_PYTHONPATH="$PG/data/ebr"
export APPTAINERENV_OMP_NUM_THREADS=3 APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export APPTAINERENV_SLURM_JOB_ID="$job" APPTAINERENV_WANDB_MODE=disabled
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
# Each independent process seeds the model afresh. Only this process's output is writable.
for phase in audit paired private; do
    run="$top/$phase/$job"
    mkdir -p "$run"
    export APPTAINERENV_TRITON_CACHE_DIR="$run/triton"
    if [[ $phase == audit ]]; then
        args=(audit "$seed")
    else
        args=(train "$seed" "$job" "$phase")
    fi
    srun apptainer exec --nv --bind "$ROOT:$ROOT:ro" --bind "$run:$run" \
       --bind "$PG/data:$PG/data:ro" --bind "$PG/jobs/9702898:$PG/jobs/9702898:ro" \
       --bind "$PG/jobs/9702899:$PG/jobs/9702899:ro" --pwd "$DEST" "$PH_SIF" \
       python -u revise.py "$PG/data" "$run" "$cache" "$ROOT/readers" "${args[@]}"
    test -s "$run/environment.json"
    if [[ $phase == audit ]]; then
        test -s "$run/audit.json"
    else
        test -s "$run/config.json"
        test -s "$run/done.json"
        test -s "$run/train.jsonl"
        test -s "$run/ema_16000.pt"
    fi
done
