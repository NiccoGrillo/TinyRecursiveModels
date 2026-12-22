# C8 · Running and interpreting the Isambard comparison

[Study design](C8_LOCK.md) · [Recorded jobs](evidence/c8.json) · [Results notebook](../../docs/parallel_hypotheses/results.html#next)

C8 asks whether one Energy-Based Reasoner (EBR) learns two useful search strategies. All four models train from scratch for 50,000 updates with seed 17 on the same 1,000 Maze-Hard training layouts. Each update pairs 32 puzzles across two groups of attempts with independent initial states and noise. The paired loss gives more credit to the attempt closer to the supplied answer. Split models give each role its own four output matrices throughout the recurrence.

## Recorded requests

| Job | Arm | Output matrices | Endpoint loss |
| --- | --- | --- | --- |
| 9851178 | tied_mean | Shared | Ordinary mean |
| 9851177 | tied_pair | Shared | Paired |
| 9851176 | split_mean | Role-specific | Ordinary mean |
| 9851175 | split_pair | Role-specific | Paired |
| 9851709 | score | All four final models | Evaluate after all four succeed |

The verified `afterok` dependency uses the parent IDs in table order. These five jobs are already submitted. Each uses one GH200 for at most nine hours per fit or four hours for scoring. Pending requests count toward the five-job limit.

## Reproduction

Use the [verified A3 source bundle](evidence/q1.sha256) at `$base/q1`. Set `$stage` to a fresh private directory and run these commands from the repository root.

```bash
src=experiments/normalized
bash "$src/c8_stage.sh" "$base/q1" "$stage/c8fit1"
bash "$src/c8_stage.sh" "$base/q1" "$stage/c8score1" "$stage/c8fit1"
for tag in c8fit1 c8score1; do
    cmp "$stage/$tag/hashes.txt" "$src/evidence/$tag.sha256"
done
```

Place the bundles under `c8/src` in the standardized Isambard root. Set `PH_SIF` to the pinned container. The [training job](c8_train.slurm) uses the original training-only solver tree. The [score job](c8_score.slurm) also needs original solver 9772335, local reader 9787808 and the official test CSV under `evaluate/data`.

For a fresh run, call the [launcher](c8_submit.sh) as `bash c8/src/$tag/c8_submit.sh "$tag" "$request"`. With the fit tag, request one arm by name per call. With the score tag, supply the four new job IDs separated by colons in table order. Preserve `c8/requests.txt` and use a new version for retries. Scoring requires matching fit manifests and complete from-scratch exports.

## Verification and interpretation

Run [c8_snapshot.py](c8_snapshot.py) from the standardized root. Check first gradients, arm identities and verified receipts. Verify the score job’s `aggregate.json` digest against the snapshot. Its `matches_mix1_counts` flag checks the original solver’s first draw for 924 available references, 884 returned references and 946 strict successes. Keep weights and per-layout files on Isambard.

Each letter in AA, AB, BA or BB assigns one role to four starts. Each start runs 42 steps, giving 336 updates per maze and 84 steps across two sequential groups. The [live runs](c8_live.py) hold noise and the original A3 reader fixed. All tied assignments must agree. The [scorer](c8_score.py) seals every choice before opening answers.

Read [the primary comparison](c8_stats.py) first. For `split_pair`, average AB and BA and compare with AA and BB separately. All four lower 95% bounds must exceed zero, covering both **available exact** (any attempt found the reference) and **returned exact** (the reader chose it) against each baseline. Keep the three draws together per maze. Check strict shortest paths separately because other routes can be valid.

Use `split_mean` to assess the paired loss and `tied_pair` to assess splitting weights. Splitting adds 524,288 stored parameters at the same active work. The reader was trained on the original solver. This single-seed public benchmark tests complementary search and cannot establish communication between attempts.
