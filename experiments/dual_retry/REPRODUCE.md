# Reproduce the two-retry comparison

[Decision before generation](https://github.com/NiccoGrillo/TinyRecursiveModels/blob/acf92f81d283d62a2dc70fd39eb55436d1c208fe/experiments/dual_retry/LOCK.md) · [Policies](policy.py) · [Evaluation](evaluate.py) · [Checks](verify.py)

## Public replay

From the repository root in the TRM experiments environment, run

```bash
export PYTHONPATH=.:scripts OMP_NUM_THREADS=2
python -W error -m pytest -q experiments/dual_retry
python -W error -m experiments.dual_retry.verify
python -W error -m experiments.dual_retry.diagnostics
python -W error -m experiments.dual_retry.plot
git diff --exit-code -- experiments/dual_retry/comparison.svg
```

This loads the existing Python modules for source digests and accounting. It requires no model, original puzzles, cluster or inference. The test checks the correlated wave bootstrap against direct resampling and rejects changed histories. The verifier checks 77 source files and manifests, partitioning and memberships, earlier calibration and direct parity flags, order, padded and logical work, hardware, allocation and timing. It rebuilds all comparisons and examples. Replaying a different set of jobs needs its own ledger.

Each file under [evidence/jobs](evidence/jobs) contains 16 sequential waves of 1,024 originals. Use global row `1024*wave+index` in [ids.json.gz](ids.json.gz). Row order is always original, including balanced runs. The pool permutation puts rows into groups of 64. Work and correct cover the wave. The late and late74 entries contain paid indices for the trials ending at work 66 and 74. Each has the pre-trial saved solution flag, two exact flags after removing the temporary inputs, the immediate archive result, retirement and duplicate flags. Duplicate means matching either revised input at depth 10. Both saved and repeat always reuse the exact work-66 pair. Grid signatures permit exact replay checks without publishing puzzles.

## Regenerating the private data

Use the [previous procedure](../parked_trial/REPRODUCE.md) for the private paths, matched cohort, world exclusions, certifier, and the same pinned training-file prefix of 234,881,024 bytes. No additional download was needed. Skip the first 1,073,240 records. Before selecting, gather known digit-canonical boards and solutions from the complete prior part, including every previously selected member anywhere in the remaining suffix. The matched archive contains 1,024 reserved IDs. The builder excludes all of them, including the 896 still sealed. Only IDs are needed for that exclusion. Of the 97,063 candidate IDs, take 81,920 in the fixed salted order after removing duplicates. Check each label and uniqueness offline. In a disposable checkout with a new access-restricted staging directory use

```bash
umask 077
python -B -W error -m experiments.dual_retry.inputs --private "$PRIVATE" --matched "$MATCHED" \
    --enumerator "$ENUMERATOR" --source "$SOURCE" --out "$STAGING"
git diff --exit-code -- experiments/dual_retry/{ids.json.gz,cohort.json}
```

If byte-identical regeneration is required, use the same Python, NumPy and compression versions. The [manifest](cohort.json) includes a separate checksum of the ordered IDs.

## Isambard

The project root for this run was ph-dual-acf92f8. Use a new private ROOT containing jobs, src and data. Stage the old park1 source package from the [parent ledger](../parked_trial/evidence/evaluate-cluster.json), then overlay LOCK.md, __init__.py, inputs.py, cohort.json, ids.json.gz, policy.py, evaluate.py and run.slurm in experiments/dual_retry. The original overlay archive SHA-256 was affa90c47c61f20e085026db9ad539a53e5c8c6faca6a0a6b988240b562989c4 including the source checksum file. Match individual digests in each evaluation file as the tar metadata may change. The two job roots PH_OLD and PH_FITS point to the parent fits in ph-repair-0caa326d and the consequence reader fits in ph-effects-b13627e. Both mount read-only.

Use the same [TRM weights, base data and image](../consequence_reader/REPRODUCE.md). Put ph8-sudoku.npz, ph-synth-13dec/{step_16275,all_config.yaml}, cal.npz from the consequence reader and dual.npz under data. No held-out split file is used. Export absolute paths for ROOT, PH_SIF, PH_FITS and PH_OLD.

```bash
set -euo pipefail
umask 077
cd "$ROOT"
export PH_SIF PH_FITS PH_OLD PH_REPO="$ROOT/src/dual1" PH_OUT="$ROOT/jobs"
export PH_DATA="$ROOT/data" PH_FRESH="$ROOT/data"
test ! -e src/jobs.txt
test -z "$(squeue --me --all -r -h)"
for mode in 0 1 2 3 4
do
    active=$(squeue --me --all -r -h)
    test "$(printf '%s\n' "$active" | awk 'NF{n++}END{print n+0}')" -lt 5
    job=$(sbatch --parsable --time=120 --job-name=ph-dual-trial --mem=24G \
        --chdir="$PH_REPO" --output="$PH_OUT/%j.log" \
        "$PH_REPO/experiments/dual_retry/run.slurm" evaluate "$mode")
    echo "${job%%;*} dual1 120 evaluate $mode" | tee -a src/jobs.txt
    sleep 3
done
```

Use a single submitter. Retrieve src/jobs.txt and each jobs/ID/evaluate.json.gz. Collect allocation.psv using `TZ=UTC sacct -nX -P -j IDS --format=JobID,State,ExitCode,ElapsedRaw,Submit,Start,End,TimelimitRaw,AllocTRES`. Keep reruns separate from the historical evidence. The reported timing is synchronized whole-wave wall time including memory copies, proposal work and returning grids to the host. Diagnostic runs and calibration are included in total allocated GPU time. Only isolated runs of seed 101 enter per-policy timing.
