# Reproducing the second-round study

Use the inherited code at [b13627e](https://github.com/NiccoGrillo/TinyRecursiveModels/tree/b13627e5372bdab8879eacb8642138ba4f33bcaa) and this study directory. The [first-trial decision](BANK.md), [training and primary comparison](DESIGN.md) and [full-search execution plan](TEST.md) were frozen in stages. They are hashed into the first outputs of their respective stages. These are internal decisions recorded in the job packages, without external registration.

## Audit without checkpoints

From the repository root in the experiments environment, run the following. They read archived outcomes and test synthetic tensors. No model evaluation or training is needed.

```bash
export PYTHONPATH=.:scripts OMP_NUM_THREADS=2
python -W error -m experiments.consequence_reader.report
python -W error -m experiments.consequence_reader.diagnostics
python -W error -m experiments.consequence_reader.pathways
python -W error -m experiments.consequence_reader.plot
python -W error -m pytest -q experiments/consequence_reader experiments/recurrent_repair \
  experiments/live_pairing experiments/symbol_pairing experiments/released_digits \
  experiments/clocked_trials experiments/adaptive_depth
```

[report.py](report.py) traces source fingerprints to the raw files. It checks population order, training pairs, calibration selection, work, answer selection, paid timing, uncertainty and claim criteria. [diagnostics.py](diagnostics.py) is descriptive. It decomposes solved grids and accounts for changes in compute that spill over to puzzles with the same proposed action. [pathways.py](pathways.py) reconstructs the shorter horizon, exact transitions from the second trial to the end and the serial comparison. Rows and columns of each transition table are ordered as neither correct, rival only, paired only, both correct. Rows identify immediate archive status, columns the final answer. The sum over seeds counts puzzle–fit cases. No diagnostic changes the decision. Outcome digests allow comparing a replay without publishing the grids.

Each of the five `evaluate-i.json.gz` files in [evidence](evidence) contains 16 consecutive 1,024-puzzle waves. A puzzle index equals 1,024 times the wave number plus its zero-based row. Look it up in the test list of [ids.json.gz](ids.json.gz). For each policy, `correct` and `work` cover all rows. Other vectors are indexed by `joint.ids` or `serial.ids`, the funded second trials. `prior` is the saved grid's correctness before the trial. `released` records either first copy separately. The second trial has per-copy `errors`, `repeated` and `exact`, then immediate saved correctness `post`. In the paired reader records, `changed` indicates a difference in any of the ten second assignments relative to each matched rival. The joint solve shares identical operations for efficiency. Only separately timed executions count toward the time comparison.

## Private inputs

Use the first 201,326,592 bytes of [the pinned Sudoku-Extreme training file](https://huggingface.co/datasets/sapientinc/sudoku-extreme/resolve/58942f96baeb572ca3127e2a9e9c70f330783d6b/train.csv). Verify SHA-256 `ae1510d2af1e5b26d0a8b530b0d71328423931278e4c52b3039503ec26a55b79` and the earlier [128 MiB source](../recurrent_repair/controls.json). All 715,317 complete records in the old prefix are skipped. The [generator](inputs.py) verifies the previous 516,096 IDs and excludes them, private development and reserved IDs, and available digit-canonical question and solution duplicates. The original 896 only enter by ID. Geometric variants and unknown overlap with public checkpoint training remain possible.

Follow the [earlier recipe](../symbol_pairing/REPRODUCE.md) for private exclusions, matched cohort and certifier. Use a disposable checkout, with a new access-restricted staging directory.

```bash
umask 077
python -W error -m experiments.consequence_reader.inputs --private "$PRIVATE" --matched "$MATCHED" \
    --enumerator "$ENUMERATOR" --source "$STAGING/train.part" --out "$STAGING"
git diff --exit-code -- experiments/consequence_reader/{cohort.json,ids.json.gz}
```

The [manifest](cohort.json) binds the three private NPZ files. Each carries IDs, inputs and targets in the recorded order. Tokens are 1 for a blank and 2 through 10 for digits 1 through 9. Inputs are hashed as bytes of the digits with blanks set to zero before token offsets. The certifier checks uniqueness offline. No certifier calls occur in a live solve. The new reader uses **all** funded examples with no error filter. Never substitute a previous training table.

## Isambard replay

Use the protected project area, one GH200 per job, the existing PyTorch 25.05 SIF, and the [previous study's prerequisites](../recurrent_repair/REPRODUCE.md). `PH_OLD` points to the immutable earlier job root in its [training ledger](../recurrent_repair/evidence/train-cluster.json), containing jobs 9545346, 9545348 and 9545349. Keep the original job IDs under that root. The current first reader is parent-17. Rotation also needs parent-47. The position maps come from the parent-17 weights. TRM uses the public step 16275 weights with SHA-256 `20e9dc7ebf83b9b41a8b3f58f5fd94ee3a7eb0b0d245bdeeb14e2f1488d1daaf`.

Export absolute paths for `PH_REPO` (current source), `PH_SIF`, `PH_DATA` (containing `ph-synth-13dec/{step_16275,all_config.yaml}` and `ph8-sudoku.npz`), `PH_FRESH` (new NPZs inside PH_DATA), `PH_OLD` and a fresh writable `PH_OUT`. Keep source, data and old jobs read-only inside the container. Store new job artifacts separately from the preserved package and evidence. Use the same one-device batch environment, TF32 off, native TRM BF16, new training in BF16 autocast with FP32 masters and both proposal networks evaluated in FP32.

```bash
set -euo pipefail
umask 077
submit_consequence_job() {
    local phase=$1 mode=$2 limit=01:00:00 jobs
    if test "$phase" = bank; then limit=00:30:00; fi
    jobs=$(squeue --me --all -r -h)
    test "$(printf '%s\n' "$jobs" | awk 'NF{n++}END{print n+0}')" -lt 5
    sbatch --time="$limit" --job-name="ph-eff-$phase" --mem=16G --parsable \
      --chdir="$PH_REPO" --output="$PH_OUT/%j.log" \
      "$PH_REPO/experiments/consequence_reader/run.slurm" "$phase" "$mode"
}
```

1. Call `submit_consequence_job bank i` for modes 0–3. Each covers 48 training and four calibration waves. The [bank ledger](evidence/bank-cluster.json) points to the raw JSON and each record gives the hashes of the private training and calibration arrays. The four reserved steps for the next trial are excluded from bank work. The previous solver must reproduce the covered prefix.
2. With the new bank ledger in place call `submit_consequence_job train i` for modes 0–4. The [five jobs](evidence/train-cluster.json) cover six fits each. Each record maps a fit name to the hash of its private `<arm>-<seed>.pt` state dict in the same job directory. Keep all 24 epochs of outcome statistics. Verify the selected epoch and identical orders and initializations within seed.
3. After fitting and recording the evaluation decisions, verify the test file and run `submit_consequence_job evaluate i` for modes 0–4. The [evaluation ledger](evidence/evaluate-cluster.json) binds the compressed records. Each process rechecks the old implementation on calibration and compares joint and independent policies before recording fresh outcomes. Use [policy.run_policy](policy.py) with a 1,024 × 81 token array, the loaded TRM, frozen networks and fitted modules for a standalone wave. It expects at least one recipient at step ten, as on the study waves. Pass the original wave number to reproduce random association. The API returns grid, confidence, work and padded charges.

Build a new ledger after **each** stage in a separate replay checkout. Preserve mode order. Record private root, inherited revision, source package and SHA-256, job ID mapping to allocation details, relative raw path mapping to local filenames and local filename mapping to SHA-256. Use `sacct -nX -P --format=JobID,State,ExitCode,ElapsedRaw,Start,End,TimelimitRaw,AllocTRES`. Check completion and scheduler time as well as result hashes before moving on. The source packages `bank1.tgz`, `fit1.tgz` and `eval1.tgz` successively overlay the previous study's `ctrlrun1` source. The raw files bind the expanded source contents separately. The earlier-stage ledgers are part of the next stage's source digest. Never replace the archived ledgers in the original checkout.
