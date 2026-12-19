# Reproducing the serial comparison

The [protocol](LOCK.md) and generator were committed at [755d1c0](https://github.com/NiccoGrillo/TinyRecursiveModels/commit/755d1c02d985fc1c99ddc6bcefe9b5ccc04357db) before generating any evaluation cases. The new evaluation file, all upstream models and all checkpoints remain private.

## Data preparation without a model

Use the [original files](../alternative_descent/REPRODUCE.md) at the pinned revisions. Set OFFICIAL to the directory containing the official train.csv and test.csv. Use a fresh private directory for PRIVATE, beside the checkout. The development sample and transfer sample are fixed. Stop on any digest, route, or overlap error. Training reads only the original train.csv.

```bash
set -euo pipefail
umask 077
P=experiments/maze_transfer
c++ -std=c++17 -O3 -pthread "$P/generate.cpp" -o "$PRIVATE/generate"
"$PRIVATE/generate" 29111 256 4 > "$PRIVATE/development.csv"
"$PRIVATE/generate" 12840417 12800 4 > "$PRIVATE/transfer.csv"
python -m experiments.maze_transfer.validate "$PRIVATE/transfer.csv" --rows 12800 \
  --official "$OFFICIAL" --dev "$PRIVATE/development.csv" \
  --unique "$PRIVATE/unique.txt" --out "$PRIVATE/validation.json"
cmp "$PRIVATE/unique.txt" "$P/evidence/unique.txt"
cmp "$PRIVATE/validation.json" "$P/evidence/validation.json"
python -m experiments.maze_transfer.stage "$PRIVATE/packages2" > "$PRIVATE/code.json"
cmp "$PRIVATE/code.json" "$P/evidence/code.json"
```

[stage.py](stage.py) verifies the eight files from the corrected serial run and the source of the original predictor. It builds independent directories for the unchanged solver, the plain control and the transfer evaluation. The evaluation uses only four passes, two new draw seeds, a new input digest and a larger count. The test compares the inference functions' syntax trees. Prediction arrays stay in memory until scoring. Only the outcome flags, energies and winners are archived. The training code runs unchanged on Isambard in the original PyTorch 25.05 image. The official Maze evaluation code is in the pinned EBR archive.

## Isambard

The study root is ph-transfer-b409792 within the existing private project area. For a new run create a separate private ROOT with jobs, src and data. Stage the [same training data, pinned EBR tree and weights](../alternative_descent/REPRODUCE.md). Leave out test.csv. Copy packages2, code.json and launch.py into src. Copy only config.json, done.json and ema_8000.pt for job 9632856 from the parent study into jobs/9632856. The [launcher](launch.py) is pinned to that original training job and checks its SHA-256. A from-scratch rerun must reproduce or explicitly replace that ID and digest and would be a different fit. Do not mix ledgers across roots.

```bash
export ROOT PH_SIF
cd "$ROOT"
python3.11 -u src/launch.py fit
# When all three fits finish, verify all four training sources and digests.
python3.11 src/launch.py check
# Only now stage transfer.csv as data/maze/test.csv in this new ROOT.
python3.11 -u src/launch.py predict
```

Each request uses one GH200 and a limit of 180 minutes. Run a single submitter at a time. It checks all outstanding user jobs and refuses to exceed five. The fit.tsv and predict.tsv ledgers make resumption possible. The submitter returns when the last submission is recorded. Inspect squeue, the Slurm logs, done.json and predict.json for completion. Use the same TZ=UTC sacct command and fields as in the parent study. The reused job is accounted for once in that study.

## Offline verification

Collect fit.tsv, predict.tsv and allocation.psv in evidence. For each new fit collect config.json, train.jsonl, environment.json and done.json under evidence/jobs/ID. Collect environment.json, predict.json and outcomes.npz for each prediction job. Keep all other outputs private. Run from the repository root with Python and NumPy.

```bash
python -m pytest -q experiments/maze_transfer
python -m experiments.maze_transfer.verify
```

The verifier reconstructs the staged source hashes, checks all four fits including the parent log, verifies the source, seeds, environment, checkpoint, ledger and data hashes of all five evaluation archives, checks reservations in both studies, and recomputes both the [locked endpoints](report.py) and [descriptive transition tables](transitions.py). The optional `--write` flag regenerates the JSON summaries from newly retrieved evidence. It never submits jobs.
