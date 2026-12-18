# Reproducing recurrent repair

The readable [six-page notebook](../../docs/parallel_hypotheses/notebook.pdf) is the entry point. The [bank specification](BANK.md), [training protocol](LEARNING.md) and [test lock](ASSESSMENT.md) were fixed in stages. The [proposal pilot](PILOT.md) was motivated by the first completed calibration fit and uses the same calibration puzzles. Use inherited code from [70ce1c6](https://github.com/NiccoGrillo/TinyRecursiveModels/tree/70ce1c66e8b2ecfe0323359c170538ad30506f25) together with this experiment directory. No change to a previous experiment is required.

## Public audit

Run from the root with the existing experiments environment. This only uses archived outcomes, synthetic tensors, file hashes, and CPU arithmetic. The previous technical study's [membership checks](../live_pairing/report.py) are part of the audit.

```bash
export PYTHONPATH=.:scripts OMP_NUM_THREADS=2
python -W error -m experiments.recurrent_repair.selection
python -W error -m experiments.recurrent_repair.report
python -W error -m experiments.recurrent_repair.steering
python -W error -m experiments.recurrent_repair.replication_report
python -W error -m experiments.recurrent_repair.review
python -W error -m experiments.recurrent_repair.control_report
python -W error -m experiments.recurrent_repair.plot
python -W error -m pytest -q experiments/recurrent_repair experiments/live_pairing \
    experiments/symbol_pairing experiments/released_digits experiments/clocked_trials experiments/adaptive_depth
```

[report.py](report.py) independently reconstructs training extensions, checkpoint selection, matching seed orders, bootstrap results, cost, padded work, controls and attribution decisions. For each of the 48 test waves, the 1,024 rows follow consecutive entries in the test split of [ids.json.gz](ids.json.gz). Only indices `ids` enter the second trial. Arrays `hard`, `missing`, `prior`, `post`, `mean` and `confidence` are aligned to those indices. Confidence is from the final archive. Each model matrix has those same columns and five rows in order of fused outputs at 2, 4 and 8, then private output A and B at 8. The live arrays have 1,024 columns each. Restore clues when reading a predicted digit grid. The native archive uses the 11-class output directly, with an explicit audit of projected scores on survivors. Resample waves, preserving paired outcomes. These intervals condition on the three fits.

## Private inputs

Only original training-set records from [Sudoku-Extreme](https://huggingface.co/datasets/sapientinc/sudoku-extreme/resolve/58942f96baeb572ca3127e2a9e9c70f330783d6b/train.csv) enter this study. Take bytes 0 through 134,217,727 inclusive of the pinned file, verify both the [new digest](cohort.json) and the [old prefix](../live_pairing/cohort.json). Skip all 358,156 complete records in the first 64 MiB. Use the private exclusions and certifier from the [prior recipe](../symbol_pairing/REPRODUCE.md). Each full question is hashed as the 81 zero-for-blank integer bytes before any token offsets. Exclude known puzzle IDs and available digit-canonical question and solution duplicates. The original 896 are only excluded by ID and remain sealed. We have no guarantee about geometric equivalents or full provenance of checkpoint pretraining. Output grids, IDs with questions, and trained weights stay in private storage.

```bash
umask 077
python -W error -m experiments.recurrent_repair.inputs --private "$PRIVATE" --matched "$MATCHED" \
    --enumerator "$ENUMERATOR" --source "$STAGING/train.part" --out "$STAGING"
git diff --exit-code -- experiments/recurrent_repair/{cohort.json,ids.json.gz}
```

The generated train, cal and test NPZ files contain IDs, input tokens and target tokens. Blank is 1 and digits use 2 through 10. Place the files under a new private `PH_FRESH` directory within `PH_DATA`, staging test only once decisions are locked. Jobs verify the file digests. The hash of the membership file and the actual order within every input are both checked.

## Cluster

Use Isambard and its existing one-GH200 PyTorch 25.05 SIF, pinned full-size step 16275 and resolved config. The jobs disable TF32. Native TRM is BF16. The corrector trains in BF16 autocast with FP32 master parameters and evaluates in FP32. Every raw record includes source digests, device and library version. Each cluster ledger identifies the source archive, SHA, job directories and immutable result hashes. Archive compression and upload metadata are machine-specific. The later source archives reuse the independently hashed membership file from the bank package. A fresh replay needs a separate evidence directory, matching regenerated ledgers and a new PH_OUT. Do not overwrite this evidence.

As in [the previous study](../live_pairing/REPRODUCE.md), set the absolute checkout `PH_REPO`, `PH_SIF`, `PH_DATA`, `PH_FRESH` and a private `PH_OUT`. The Slurm scripts request two hours and a single GPU. No cumulative cap. Above ten hours per job requires approval. Check every submission and keep at most five outstanding including pending jobs.

```bash
set -euo pipefail
umask 077
submit_repair_job() {
    module_name=$1
    run_mode=$2
    wrapper=$3
    jobs="$(squeue --me --all -r -h)"
    test "$(printf '%s\n' "$jobs" | awk 'NF{n++}END{print n+0}')" -lt 5
    sbatch --job-name="ph-repair-$module_name" --mem=16G --parsable --chdir="$PH_REPO" \
        --output="$PH_OUT/%j.log" "$PH_REPO/experiments/recurrent_repair/$wrapper.slurm" "$module_name" "$run_mode"
}
```

1. Call `submit_repair_job bank i run` with modes 0–3. Each completes 48 training and four calibration waves on a frozen schedule with no fits. [The bank ledger](evidence/bank-cluster.json) points to the immutable JSON outputs and these in turn point to checksummed private tables. The solver finishes each wave before receiving any labels. Recreate [calibration statistics](evidence/calibration.json) by running [calibration.py](calibration.py) in the private output root with this ledger.
2. Call `submit_repair_job train i run` with modes 0–2. The [training jobs](evidence/train-cluster.json) each fit all five arms in randomized order and save one state dict per arm. The matrix of log same-digit frequencies, its centered version, a two-step map, and a uniform off-diagonal kernel are fixed buffers from the training records. Gradients propagate through all eight rounds. The master weights, rounded changes, route effect, symmetry and private isolation checks are logged.
3. For the exploratory pilot call `submit_repair_job pilot 0 proposal` after the seed-17 pooled checkpoint is complete. [pilot.py](pilot.py) pins job 9545346 for this historical replay. Update the path only for a new independent run. Verify its weight hash against the selected fit. Run [selection.py](selection.py) on the [pilot results](evidence/pilot-0.json).
4. With all fits final, run `submit_repair_job evaluate i run` for modes 0–3. The [test ledger](evidence/evaluate-cluster.json) binds result files, package and elapsed times. Fit and job order is significant. Additional trials must use independent cohorts if proposed after examining these results.
5. Use `submit_repair_job propose i proposal` for modes 0–3 under the [steering lock](FOLLOWUP.md). The [separate ledger](evidence/proposal-cluster.json) covers these runs. Each record includes schedule timing, intervention and answer digests, whole-grid correctness, per-row work and correctness of the immediate saved answer and the proposed assignments. The two test passes share the assessment cohort. The [steering audit](steering.py) requires identical histories, work and reference answers to the original live comparison, and equality of the timed policies with the joint replay.

For each phase keep an immutable source package, upload with SHA-256 verification, and add each finished job in **mode order** to its ledger. Each ledger contains a mapping from job-relative raw path to local filename (phase, hyphen, mode, then .json or .json.gz), SHA-256 hashes keyed by local filename, source tar hash, base revision, private root and allocation records. Verify with `sacct -X -P --format=JobID,State,ExitCode,ElapsedRaw,Start,End,TimelimitRaw,AllocTRES`. The source and raw data digests are checked separately. Do not mix regenerated files into the published historical run.

## Replication and controlled challenge

Reuse the pinned 128 MiB source above, privacy settings, earlier exclusions and certifier. Run in a private working copy after the first membership file exists. The second generator reads both previous lists. Do not mix the files across experiments or substitute another training table.

```bash
python -W error -m experiments.recurrent_repair.replication_inputs --private "$PRIVATE" --matched "$MATCHED" \
    --enumerator "$ENUMERATOR" --source "$STAGING/train.part" --out "$STAGING"
python -W error -m experiments.recurrent_repair.control_inputs --private "$PRIVATE" --matched "$MATCHED" \
    --enumerator "$ENUMERATOR" --source "$STAGING/train.part" --out "$STAGING"
git diff --exit-code -- experiments/recurrent_repair/{replica,controls}.json{,.gz}
```

The [replication manifest](replica.json) binds 49,152 rows of `replica.npz` and the [control manifest](controls.json) binds 32,768 rows of `controls.npz`. Transfer each to the protected PH_FRESH with its recorded checksum at the appropriate stage. The manifest hashes are SHA-256 over the actual files. All original 896 IDs were exclusion-only. No labels from that set are used in certification or scoring.

6. Under the [replication decision](REPLICATION.md) run `submit_repair_job replicate i replication` for modes 0–3 and `submit_repair_job policy 0 policy` on calibration. The [four jobs](evidence/replicate-cluster.json) handle 12 consecutive waves each. The [standalone job](evidence/policy-cluster.json) compares all 21 variants on the first 1,024 calibration inputs. The replica1 source package overlays proof1 and reuses the bank membership, then standalone1 overlays replica1. See [policy.py](policy.py) for exact arguments and output.
7. For [the controlled test](CONTROL.md) use `submit_repair_job snapshot i control` for modes 0–2. The [six new fits](evidence/snapshot-cluster.json) use the identical training and calibration banks and reproduce the orders of the old fits with the same seed. Check the names and digests before loading the two new files per seed. The new rules use a derived input of the same dimensions, with no change to the original network.
8. Use `submit_repair_job control_cal i control` for modes 0 and 1. The [calibration jobs](evidence/control_cal-cluster.json) select the two simple controls on all 16 waves. Bind these records and the snapshot records to their respective ledgers before opening fresh outcomes. Then run `submit_repair_job control_run i control` for modes 0–3. The [comparison jobs](evidence/control_run-cluster.json) cover 8 waves each. Their two-hour requests were shortened to 30 minutes while pending. They first compare standalone output against the joint run on calibration, including the previous two-round implementation. They shuffle the execution order within each test wave and check grid, confidence, work, funded ID and intervention parity.
9. The source packages snapshot1, ctrlcal1 and ctrlrun1 successively overlay standalone1. A pre-test review isolated the cache write to the temporal estimator. It was unreachable on the calibration formulas. For archival verification, [calibration_hash](control_run.py) verifies the former source text by reversing exactly that one-line change. The final protocol uses the corrected implementation. A fresh calibration can also use it.

### Reading the evidence

Each compressed wave stores a full vector of work, final exactness per original and an output digest per policy. The start and trial sections index subsets of those rows and record immediate archive success and per-copy results. In the replication, `covered` indicates that one copy got every temporary clue right. In the control run, `errors` counts wrong proposed digits separately for each copy. A-only records have just one row for that field. In the joint computation a tensor may include the other arm's second candidate. Only paid predictions can enter any archive. Independent execution of the single-copy arm issues exactly one intervention per guided trial. Only standalone timings count as policy measurements.

**Standalone interface.** Use `policy.run_policy(model, x, nets, "double-17")` with a 1,024 × 81 token array and the frozen and fitted networks. The API returns grid, confidence, active TRM work, physical TRM steps, active and physical reader calls. It expects at least one recipient at depth ten, as on the study waves. The batch comparison in [replicate.py](replicate.py) obtains the first pair's readouts from the included current policy. Calling that internal loop alone for pooled or mean-fixed would omit the readouts. The wrapper routes those cases to the independent implementation from [propose.py](propose.py). In the new comparison [control_run.models](control_run.py) and [control.solve](control.py) implement all second-study variants with the same no-label interface. Use one name at a time for resource estimates.
