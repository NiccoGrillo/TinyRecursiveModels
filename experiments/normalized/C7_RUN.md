# Running the original Maze-Hard comparison

The [checkpoint comparison](MIX_LOCK.md) uses existing full-data EBR weights and local readers. The [correction study](C7_ROLES.md) requires [four new training-only solvers](C7_FOLDS.md). These are independent studies. The result of the first does not determine the training recipe for the second.

## Versioned code

Use the authenticated A1 solver bundle `s1` and A3 evaluation bundle `q1` from the [standard study](README.md). Run from the repository root with a new private staging directory. The scripts check the input manifests. Preserve the shell glob order used in the archived digests and compare all four manifests before upload.

```bash
python -m experiments.normalized.fold_stage "$base/s1" "$stage/fold1"
bash experiments/normalized/mix_stage.sh "$base/q1" "$stage/mix1" experiments/normalized/MIX_LOCK.md
cp experiments/normalized/mix_submit.sh "$stage/mix1/"
(cd "$stage/mix1" && shasum -a 256 mix_submit.sh >> hashes.txt)
bash experiments/normalized/roles_stage.sh "$base/q1" "$stage/fold1" "$stage/roles1" "$stage/roleeval1"
for version in fold1 mix1 roles1 roleeval1; do
    cmp "$stage/$version/hashes.txt" "experiments/normalized/evidence/$version.sha256"
done
```

On Isambard use the same normalized root, pinned container in `PH_SIF`, and the A3 readers in job 9787808. Put fold1 and roles1 in `c7/src`, mix1 in `mix/src` and roleeval1 in `c7eval/src`. Copy the training-only source and training data from `solver/data` to `c7/data`. Never place a test split there. Verify each manifest in its own directory. Keep `c7/requests.txt` append-only. It records job ID, bundle version, method, parent IDs or seed, and minutes.

## Submission and recovery

The first wave used `bash c7/src/fold1/c7_submit.sh fold1 fold0` through `fold3`, then `bash mix/src/mix1/mix_submit.sh mix1` from the normalized root. Do not repeat these submissions. The four teacher IDs in fold order are 9834158, 9834255, 9834261 and 9834265. The MIX1 evaluation is 9834358.

Use the command below from the same directory to reconcile the two dependent requests. It checks the existing ledger under a shared submission lock. It skips a previously recorded request and exits with code 4 when all five slots are in use. An optional seventh argument bounds the minutes to retry when full. Check `c7/requests.txt` and scheduler accounting before resuming. A waiting shell is not a GPU reservation.

```bash
bash c7/src/roles1/roles_submit.sh roles1 roleeval1 9834158 9834255 9834261 9834265
```

The joint 540-minute job fits three independent corrections on matched data and draws. The 120-minute scoring job requires that fit to succeed. Every allocation requests one GPU. Pending and running requests both count toward the five-slot cap. A completed teacher must also export its final solver. The training driver checks every teacher receipt, held-out membership, solver weight hash and training source. Only a joint final EMA may enter scoring. If a time guard trips, inspect the saved progress and use a separate, recorded resume submission after verifying identity. The driver accepts `--resume` pointing to an incomplete job directory. The ordinary dispatcher never retries a failed training or silently substitutes a different version.

## Results

Run [c7_snapshot.py](c7_snapshot.py) in the normalized root. Save its JSON output to [the job snapshot](evidence/c7.json). Verify a completed result against its recorded SHA-256 digest and code version before importing the unchanged aggregate. The short notebook reads MIX1 from `evidence/mix.json` when available. Keep prediction arrays, per-layout labels and weights on Isambard. Use the [notebook guide](../submission/atlas/README.md) to rebuild both pages together.
