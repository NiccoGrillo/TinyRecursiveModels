# Reproducing the symbol experiment

The [design](DESIGN.md) fixes the task and population, [learning plan](LEARNING.md) fixes the original models, and [extension](SHARED.md) fixes the second family after looking only at calibration. All models and the counterfactual tables were run on Isambard via `u6aag.aip2.isambard`. Use the files on this branch for the experiment and the imported source files as of `38fc9efc904ee5a6ace893d4be7842aba9c2dbc1`. Every raw record identifies the files executed. The stored SHA-256 digests in each Slurm ledger bind those records to the job outputs and original package. The package digest identifies the original upload. Tar metadata can differ on a fresh checkout.

## Verification without the private tables

Use the repository root with the usual experiment dependencies. The four targeted directories exercise observations, masks, arithmetic and stored evidence. No model or training job runs during these checks.

```bash
export PYTHONPATH=.:scripts OMP_NUM_THREADS=2
python -m pytest -q -W error experiments/symbol_pairing experiments/released_digits \
    experiments/clocked_trials experiments/adaptive_depth
python -m experiments.symbol_pairing.report
python -m experiments.symbol_pairing.diagnose
python -m experiments.symbol_pairing.plots
```

[report.py](report.py) verifies the split, inputs, trained checkpoint records, selected epochs, numerical checks, evaluation records, paired comparisons and job costs. [diagnose.py](diagnose.py) computes the exploratory decompositions after the study. The [conditional follow-up](PATHS.md) was not triggered. The two compressed prediction files each contain the fresh population indices, earlier success flags, action outcomes over the three budgets, shared-candidate and correctness flags by site pair, plus the sign predictions from each policy. The sign is +1 for aligned, −1 for crossed, 0 for an equal mixture. A target value of 0 means at least one correct digit is absent. Read action indices as in the [previous study](../released_digits/README.md). Stored predictions never include complete solution grids.

## Data

Use a private working copy for regeneration. The [builder](cohort.py) writes `ids.json.gz` and `cohort.json` in the experiment directory. Verify them against Git and check the archive digest before uploading. `$SOURCE` is the [same pinned 32 MiB prefix](../released_digits/README.md) as the previous experiment. Use the same certification executable, matched archive and earlier private membership files. The builder excludes all complete records in the first 8 MiB, the 73,728 originals in the previous experiment, known training IDs, reserved IDs and available digit-canonical forms. The 896 reserved boards remain sealed. Neither geometric symmetries nor unknown public pretraining overlap are fully controlled.

```bash
export PYTHONPATH=.:scripts
python -m experiments.symbol_pairing.cohort --private "$PRIVATE" --matched "$MATCHED" \
    --enumerator "$ENUMERATOR" --source "$SOURCE" --out "$STAGING/confirm.npz"
git diff --exit-code -- experiments/symbol_pairing/cohort.json experiments/symbol_pairing/ids.json.gz
echo "f7cc0c5f5553a5bb2ec3876262478a5a5091ca8b1e477af4dc3d5a07d919a56c  $STAGING/confirm.npz" | sha256sum --check
```

The existing private training and calibration shards are required from [the previous bank ledger](../released_digits/evidence/bank-cluster.json), jobs 9399323–9399326. Set `PH_OLD` to that private root. Set `PH_DATA` to the absolute protected data root containing `ph8-sudoku.npz` and the public checkpoint and configuration in `ph-synth-13dec`. The [model adapter](../anchor_revision/trm_data.py) enforces the checkpoint digest. Set `PH_FRESH` to the path of `confirm.npz` under that root, `PH_REPO` to the absolute scratch checkout, `PH_OUT` to an empty private output directory and `PH_SIF` to the Apptainer PyTorch 25.05 image. Export these six variables. Use the same paths inside and outside the container.

The [training-only relation check](relation_audit.py) uses the already computed training tables and writes a small aggregate. Its only use of Sudoku units is to interpret the learned frequencies. It is isolated from model execution.

```bash
OPENBLAS_NUM_THREADS=1 python3 experiments/symbol_pairing/relation_audit.py \
    "$PH_OLD" 9399323 9399324 9399325 9399326
```

## Cluster commands

Check the whole queue before each submission. The limit is five outstanding jobs and approval above ten hours for a single job. Each command below submits one job for one GH200. Run the stages separately. The original generation and fit jobs requested 45 minutes each. The shared jobs were shortened to 20 minutes while pending. Both scoring jobs used ten minutes. Preserve the observed time limits, actual allocation times and thresholds as separate quantities.

```bash
submit_symbol_job() {
  local jobs busy
  jobs="$(squeue --me --all -r -h)" || return 1
  busy="$(printf '%s\n' "$jobs" | awk 'NF{n++}END{print n+0}')"
  test "$busy" -lt 5 || return 1
  sbatch --mem=16G --parsable --time="$1" --chdir="$PH_REPO" --output="$PH_OUT/%j.log" \
    "$PH_REPO/experiments/symbol_pairing/$2.slurm" "$3" "$4"
}
# Four fixed, disjoint slices of 12,288 originals
for shard in 0 1 2 3; do submit_symbol_job 45 run generate "$shard" || break; done
# Fit three matched seeds. Each job trains all eight conditions in random order
for seed in 0 1 2; do submit_symbol_job 45 run train "$seed" || break; done
# Fit the three seeds of the second, separately registered family
for seed in 0 1 2; do submit_symbol_job 20 shared shared "$seed" || break; done
# After checking successful job exits, supply comma-separated IDs in mode order
export PH_TEST_IDS="${FOUR_GENERATION_JOBS:?}"
export PH_FIT_IDS="${THREE_ORIGINAL_FITS:?}"
submit_symbol_job 10 shared evaluate 0
export PH_FIT_IDS="${THREE_SHARED_FITS:?}"
submit_symbol_job 10 shared evaluate 1
```

Each job writes a separate directory under `PH_OUT`. Generation writes `fresh.npz` and `fresh.json`. Training writes `train.json` and one selected `<condition>.pt` per fit. Evaluation rechecks these hashes and writes `predictions.json.gz`. The original second evaluation used an after-success dependency on the three shared jobs. Preserve the private tables and weights on the cluster. Regenerated jobs should have their own output directory and ledger, and must never overwrite the signed-off evidence. Timing includes assigned GPU time in the ledgers. The per-reader timer covers feature construction, prediction and returning the decision arrays. It excludes loading the model, reading the private tables, trial execution, label lookup and the separate renaming checks.
