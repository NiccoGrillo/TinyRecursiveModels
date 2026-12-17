# Reproducing the live two-site study

The [six-page explanation](../../docs/parallel_hypotheses/notebook.pdf) is the reader's entry point. This file covers the implementation and audit. The [frozen protocol](PROTOCOL.md) predates evaluation. Use revision 5c6becd25c5af25c7210d1e5ef924f31b0e88913 for inherited files. The [job records](evidence/live-cluster.json) identify the source package, private output root and hashes of each compressed record. The original tar is byte-specific to the upload metadata. The per-job source hashes can be verified directly against Git.

## Public verification

With the existing experiment environment, run from the repository root. This replays archived outcomes and exercises only synthetic transforms and scheduling logic.

```bash
export PYTHONPATH=.:scripts OMP_NUM_THREADS=2
python -W error -m experiments.live_pairing.report
python -W error -m experiments.live_pairing.plot
python -m pytest -q -W error experiments/live_pairing experiments/symbol_pairing \
    experiments/released_digits experiments/clocked_trials experiments/adaptive_depth
```

[execute.py](execute.py) uses the same scheduling primitive as the previous timed search and the [existing TRM adapter](../decision_stability/model.py). All recurrences, including common prefixes and the last chunks of compacted rows, run at physical width 64. One independent execution times each of the five principal policies on each wave. A separate execution reuses the untouched state between all paired policies. At a given depth and original, any still-eligible policy has advanced the identical unedited parent, so the state, priority, and ordinary one-site outputs are common. The second trial has separate copies per action, while confidence records, work and eligibility always stay separate. We checked equality with independent execution on every wave for the repeat and each separate reader seed. Only the independent passes estimate elapsed time.

A successful output record has twelve waves, each with sixteen pools of 64 consecutive originals. Stored row order matches the [membership file](ids.json.gz). For each policy, `correct` is final exactness, `winner` is the action completion step or parent step when the saved candidate appeared, and `source` is 0 for the original or 1 or 2 for a released copy. `stop` is the final confidence threshold flag. Recover the earlier stability exit by `work == 6`. For funded rows only, the arrays `before` and `after` indicate correctness of the saved grid immediately around the intervention. They do not measure whether any earlier grid was exact. The two values of `release` record correctness of the proposed copies, while `pre` and `post` give archive confidence. The wave stores a digest of the common history. No private grids are included.

Actions 0–3 are ordinary pairs at a single site. Actions 4–15 index the six pairs in lexicographic order, leaders together first and crossed second. Actions 16–21 put the leader from each site in its own copy. See [choice.py](choice.py) for the frozen policies. The capped control allows each row no more purchases than it received from the repeat schedule, with earlier retirement permitted. No policy can return to a retired or unfunded row. Consequently all changes to repeat must be within the funded subset. The alternating schedule diverges earlier. The capped comparison cannot isolate a pure causal contribution of reallocation.

## Private regeneration

Use the [previous study's setup](../symbol_pairing/REPRODUCE.md) for private world files, the matched training source and the pinned certification binary. Take bytes 0 through 67,108,863 inclusive from the same [Sudoku-Extreme training file](https://huggingface.co/datasets/sapientinc/sudoku-extreme/resolve/58942f96baeb572ca3127e2a9e9c70f330783d6b/train.csv). Verify SHA-256 `3660ec62d59fcb4bf016cc5eb2208f9eeefb1d5e51943b346aae1771b9321824`. The first 32 MiB hash must match the prior source. Exclude all complete records in that prefix, known IDs and the available digit-canonical forms. The held-out 896 are only excluded by ID. The [manifest](cohort.json) covers all 49,152 new original IDs. Geometric duplicates and undocumented overlap with the public checkpoint's training remain possible.

```bash
python -m experiments.live_pairing.cohort --private "$PRIVATE" --matched "$MATCHED" \
    --enumerator "$ENUMERATOR" --source "$STAGING/train.part" --out "$STAGING/live.npz"
git diff --exit-code -- experiments/live_pairing/{cohort.json,ids.json.gz}
echo "0e74572dce47ef694d795f179f64b4522b21bc3511400b05093db6b104cb7fb3  $STAGING/live.npz" | sha256sum --check
```

Use the same Isambard variables for `PH_REPO`, `PH_DATA`, `PH_SIF` and an empty `PH_OUT`. Export `PH_FRESH` as the absolute path to the verified live.npz within PH_DATA, and `PH_TRAIN` as the [previous private root](../symbol_pairing/evidence/shared-cluster.json) containing frozen fits 9517491, 9517492 and 9517493. Run only on Isambard. Keep the 896-board holdout sealed. At most five outstanding jobs, approval above ten hours per job.

```bash
set -euo pipefail
umask 077
for mode in 0 1 2 3; do
    jobs="$(squeue --me --all -r -h)"
    test "$(printf '%s\n' "$jobs" | awk 'NF{n++}END{print n+0}')" -lt 5
    sbatch --job-name=ph-live-run --mem=16G --parsable --chdir="$PH_REPO" \
        --output="$PH_OUT/%j.log" "$PH_REPO/experiments/live_pairing/run.slurm" run "$mode"
done
```

Every job writes `live.json.gz` in its own private job directory. Keep newly generated ledgers separate from the original evidence. To reproduce the two-cell illustration in the short notebook, run [example.py](example.py) from PH_TRAIN with the previous private table 9414892. The [saved example](evidence/example.json) contains two cells' observed masses in order of original step 6, 8, 10, released A and released B. Digits are one-based. Positions and row indices are zero-based. The answers are checked independently against the previous study's fixed-pair outcomes.
