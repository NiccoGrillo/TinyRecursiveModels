#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=72G
#SBATCH --time=09:00:00
set -euo pipefail
umask 077
arm=$1
start=$2
parent=$3
end=${SLURM_JOB_END_TIME:-$(( $(date +%s) + 32280 ))}
deadline=$((end-540))
(cd "$DEST" && sha256sum --quiet -c hashes.txt)
(cd "$PG/data" && sha256sum --quiet -c source.sha256)
(cd "$REV" && sha256sum --quiet -c readers.sha256)
test ! -f "$PG/data/test.csv"
export APPTAINERENV_PYTHONPATH="$PG/data/ebr"
export APPTAINERENV_OMP_NUM_THREADS=3 APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID" APPTAINERENV_WANDB_MODE=disabled
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR
for seed in 17 53; do
    if [[ $start == 53 && $seed == 17 ]]; then continue; fi
    if (( $(date +%s) >= deadline-180 )); then echo "defer remaining fit $seed"; exit 75; fi
    if [[ $seed == 17 ]]; then cache="$PG/jobs/9702898"; else cache="$PG/jobs/9702899"; fi
    run="$ROOT/jobs/$seed/$SLURM_JOB_ID"
    mkdir "$run"
    scontrol show job "$SLURM_JOB_ID" > "$run/slurm.txt"
    cp "$DEST/hashes.txt" "$run/code.txt"
    prior=none
    if [[ $parent != none && $seed == "$start" ]]; then prior="$ROOT/jobs/$seed/$parent"; fi
    export APPTAINERENV_TRITON_CACHE_DIR="$run/triton"
    srun apptainer exec --nv --bind "$ROOT:$ROOT:ro" --bind "$run:$run" \
        --bind "$PG/data:$PG/data:ro" --bind "$cache:$cache:ro" \
        --bind "$REV/readers:$REV/readers:ro" --pwd "$DEST" "$PH_SIF" \
        python -u c3train.py "$PG/data" "$cache" "$REV/readers" "$run" "$seed" "$arm" "$prior" "$deadline"
    test -s "$run/done.json"
done
