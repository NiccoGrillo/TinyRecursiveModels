# Replaying the 25,000-maze scoring experiment

[Pre-generation decision](https://github.com/NiccoGrillo/TinyRecursiveModels/blob/134bf86527698066e2279f77a57316e8eccc71c1/experiments/energy_transfer/LOCK.md) · [Data audit](evidence/validation.json) · [Jobs](evidence/jobs.txt) · [Resource records](evidence/allocation.psv)

## Without a checkpoint

Run from the repository root in an environment with Python 3.11+, NumPy and pytest. No model or route is loaded in the public replay.

```bash
export PYTHONPATH=.:scripts OMP_NUM_THREADS=2
python -W error -m pytest -q experiments/energy_transfer
python -W error -m experiments.energy_transfer.verify
python -W error -m experiments.energy_transfer.switches
python -W error -m experiments.energy_transfer.plot
git diff --exit-code -- experiments/energy_transfer/comparison.svg
```

[verify.py](verify.py) reconstructs the deployed sources, checks the two training records and the release digest, all five jobs, clocks, environment and CPU replay. It checks every request from submission through completion across all four Maze studies. The full report uses [report.py](report.py). All intervals resample complete mazes with paired answers and a single release, conditional on the three fixed networks and sampled starts.

Row `i` of shard `s` is zero-based generated maze `5000*s + i`. The three generators and the three energy functions are indexed by release, ordinary continuation 17, ordinary continuation 53 in that order. Each [job](evidence/jobs) contains compressed scores and binary outcomes. In groups.npz, strict, shortest, exact and confidence have axes (maze, generator, start). Energy has axes (maze, generator, scorer, start). Each confidence is the generator's mean log StableMax probability for its own decoded tokens. Take the first maximum. For an energy function select its first minimum within one pool. Never compare across scales. Outcome flags are separate from choices. The training replay, full grids and latent states remain private.

## Private preparation for a new run

Follow the [parent instructions](../maze_transfer/REPRODUCE.md) for the generator, official files, initial 12,800 and 256 examples, and the staged evaluation module. Use a fresh private working directory and the original, pinned data only. Reconstruct the 4,000-layout [reader exclusion](../trajectory_reader/REPRODUCE.md). These files are used only for leakage checks. Preserve the official test for masks only.

```bash
set -euo pipefail
umask 077
P=experiments/energy_transfer
"$PRIVATE/generate" 11289073 25000 4 > "$PRIVATE/rank-test.csv"
python -B -m experiments.energy_transfer.data "$PRIVATE/rank-test.csv" \
  "$PRIVATE/transfer.csv" "$PRIVATE/reader-test.csv" "$PRIVATE/development.csv" \
  --official "$OFFICIAL" --out "$PRIVATE/rank-validation.json"
cmp "$PRIVATE/rank-validation.json" "$P/evidence/validation.json"
mkdir "$PRIVATE/rank1"
cp "$P"/{LOCK.md,rank.slurm,score.py} experiments/alternative_descent/{backbone,descent}.py \
   "$PRIVATE/packages2/eval2/predict.py" "$PRIVATE/rank1/"
(cd "$PRIVATE/rank1" && shasum -a 256 *.py *.md rank.slurm > hashes.txt)
```

The previous transfer predictor is reused for loading the models and the parity test only. Its original 12,800-row evaluation entry point is never called. Compare hashes.txt to source.code in [report.json](evidence/report.json).

## Isambard

The original root was ph-rank-f6157ef under the private project area. Use a different ROOT for any re-execution. Stage the pinned [EBR release archive, train file, model weights and image](../alternative_descent/REPRODUCE.md) with the same layout. Copy rank-test.csv to data/maze/test.csv in the new root, separate from every training project. Put rank1 under src. Copy only config.json, done.json and ema_8000.pt for each of the two [frozen fits](../maze_transfer/evidence/jobs) into jobs/9634616 and jobs/9634617. Preserve names and digests. No optimizer or retraining is involved. Run with ROOT and PH_SIF set to absolute paths. Use a single submitter with no other jobs outstanding. The example refuses to replace an earlier submission ledger.

```bash
set -euo pipefail
umask 077
cd "$ROOT"
export PH_SIF ROOT DEST="$ROOT/src/rank1"
test -r "$PH_SIF" && test -d jobs
test ! -f src/jobs.txt
test -z "$(squeue --me --all -r -h)"
(cd "$DEST" && sha256sum -c hashes.txt)
for shard in 0 1 2 3 4
do
    active=$(squeue --me --all -r -h)
    test "$(printf '%s\n' "$active" | awk 'NF{n++}END{print n+0}')" -lt 5
    job=$(sbatch --parsable --time=120 --job-name=ph-rank-score --mem=56G \
        --chdir="$DEST" --output="$ROOT/jobs/%j.log" "$DEST/rank.slurm" score "$shard")
    echo "${job%%;*} rank1 120 score $shard" | tee -a src/jobs.txt
    sleep 3
done
```

Each job uses a single GH200. Runs halt on hash or native parity failure. Initialization uses 147181 + 1000000 times the zero-based global batch. Add 100000 times the one-based pass per noise reset. All three generators replay the same schedule. No label tensor enters selection. The CPU evaluator is hash-checked. Only after all choices in that shard does it evaluate shortest paths, preservation and exactness.

Retrieve environment.json, groups.npz and score.json for each new job, plus src/jobs.txt. Use `TZ=UTC sacct -nX -P -j IDS --format=JobID,State,ExitCode,ElapsedRaw,Submit,Start,End,TimelimitRaw,AllocTRES` with comma-separated job IDs to obtain allocation.psv. Keep the regenerated artifacts separate. Run `python -m experiments.energy_transfer.report NEW/jobs --out NEW/report.json` for independent replays. Measured costs can change on rerun.
