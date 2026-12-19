# Audit and replay

Use the [previous revision](https://github.com/NiccoGrillo/TinyRecursiveModels/tree/b6d00f71530bb18b7f8d37bf4a5d3a8d48327cdb) plus this directory. The [lock](LOCK.md), new sources and previous study sources are SHA-256 bound in each raw file. No checkpoint is required for public verification.

```bash
export PYTHONPATH=.:scripts OMP_NUM_THREADS=2
python -W error -m experiments.parked_trial.report
python -W error -m experiments.parked_trial.plot
python -W error -m pytest -q experiments/parked_trial experiments/consequence_reader \
  experiments/recurrent_repair experiments/live_pairing experiments/symbol_pairing \
  experiments/released_digits experiments/clocked_trials experiments/adaptive_depth
```

[report.py](report.py) checks every job, fit reference, input lineage, score, purchase, parity flag, hash and timing. [test_evidence.py](test_evidence.py) recomputes paired gains, losses and the main intervals from raw individual outcomes. For each of 80 waves the global index is 1,024 times the wave number plus its zero-based row. Look that index up in [ids.json.gz](ids.json.gz). Row ordering never changes. The permutation in each group identifies its actual funding pools. The joint run shares deterministic operations across 35 proposals. Three different prefixes run separately. Only complete single-policy solves enter timing comparisons. In each record early outcomes are aligned to the corresponding group’s IDs, late outcomes to the IDs in that purchase, and final exactness and work to the entire wave.

## Restricted inputs and cluster

Follow the [previous procedure](../consequence_reader/REPRODUCE.md) for private exclusions, certifier, native checkpoint, old weights, Isambard paths, protection and container. Extend the pinned training prefix to 234,881,024 bytes using [the same source](https://huggingface.co/datasets/sapientinc/sudoku-extreme/resolve/58942f96baeb572ca3127e2a9e9c70f330783d6b/train.csv). Verify [the new digest](cohort.json) and the old prefix. Skip 1,073,240 complete records. Previous membership covers 811,008 public-study IDs. Exclude known duplicates and digit-canonical forms. The original 896 remain sealed by ID. Four-fold and other geometric equivalences are not guaranteed absent. Use a disposable checkout, with a separate private staging folder.

```bash
umask 077
python -W error -m experiments.parked_trial.inputs --private "$PRIVATE" --matched "$MATCHED" \
  --enumerator "$ENUMERATOR" --source "$STAGING/train.part" --out "$STAGING"
git diff --exit-code -- experiments/parked_trial/{cohort.json,ids.json.gz}
```

Place the generated revisit.npz in PH_FRESH alongside the previous cal.npz. The [evaluation ledger](evidence/evaluate-cluster.json) points to the immutable source package, private output root and five allocated jobs. The package park1 overlays eval1. The previous bank and training directories must be available under PH_OUT with their original IDs. Use a separate replay root with those dependencies. PH_OLD still contains the original parent fits. Run only on Isambard.

```bash
set -euo pipefail
umask 077
for mode in 0 1 2 3 4; do
    jobs=$(squeue --me --all -r -h)
    test "$(printf '%s\n' "$jobs" | awk 'NF{n++}END{print n+0}')" -lt 5
    sbatch --time=01:00:00 --job-name=ph-save-evaluate --mem=16G --parsable \
      --chdir="$PH_REPO" --output="$PH_OUT/%j.log" \
      "$PH_REPO/experiments/parked_trial/run.slurm" evaluate "$mode"
done
```

Use a new ledger in mode order for a fresh replay. Record `sacct -nX -P --format=JobID,State,ExitCode,ElapsedRaw,Start,End,TimelimitRaw,AllocTRES` and SHA-256 for each output. Each job warms up on calibration, checks the previous solver, then processes 16 consecutive waves. All 38 policies have standalone execution on at least two fresh waves, with output and prior parity checks against shared runs where applicable. [policy.run_policy](policy.py) takes one full wave of 1,024 input token sequences with at least one step-ten recipient, loaded TRM, previous proposers, new readers, a policy name and the original wave number. Use the same wave number for the randomized correspondence intervention. The output contains chosen grids, confidence, individual work and dispatch charges.
