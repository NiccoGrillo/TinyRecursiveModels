# C9 · Replicating the two-role generator on the original schedule

[Question and decision criteria](C9_LOCK.md) · [Job snapshot](evidence/c9.json) · [Interactive results](../../docs/parallel_hypotheses/results.html#next)

The [C8 pilot](C8_RESULTS.md) found persistent differences between roles even with the ordinary loss. Paired resets, half as many incoming puzzles and unusually weak all-shared models made it hard to credit one training change. C9 restores the standard EBR schedule and keeps only the two sets of output matrices. The priority is whether one model can produce more useful hypotheses for the same inference work. The original A3 readers stay frozen.

## Isambard requests on 22 December 2026

| Job | Request | Purpose |
| --- | --- | --- |
| 9870463 | split17 | Two roles, seed 17 |
| 9870468 | split53 | Two roles, seed 53 |
| 9870472 | split107 | Two roles, seed 107 |
| 9870479 | tied17 | Same half-batch calls with shared weights, seed 17 |
| 9870774 | score | Wait for all four successful fits, then evaluate the final moving averages |

All use one GH200. Limits are nine hours per fit and four hours for scoring. The submitted dependencies, in table order, were verified on Isambard. Use the timestamped snapshot for actual progress. Pending jobs count toward the five-request cap.

## Reproducing the requests

Use the verified [A3 source](evidence/q1.sha256) in `$base/q1`. Set `$stage` to a new private directory. From the repository root run

```bash
src=experiments/normalized
bash "$src/c9_stage.sh" "$base/q1" "$stage/c9fit1"
bash "$src/c9_stage.sh" "$base/q1" "$stage/c9score1" "$stage/c9fit1"
for tag in c9fit1 c9score1; do
    cmp "$stage/$tag/hashes.txt" "$src/evidence/$tag.sha256"
done
```

Upload each verified bundle into the standardized Isambard root under `c9/src`. The current requests already exist. For a new campaign, use fresh tags, the pinned `PH_SIF` and the [submission script](c9_submit.sh). Pass one fit name per call. For scoring provide the four corresponding IDs in table order separated by colons. Keep the existing ledger.

The [training script](c9_train.slurm) needs only the original solver training bundle. Check initial hashes, first gradients and completed rows per half using [c9_snapshot.py](c9_snapshot.py). At 50,000 updates verify the exported solver, both role hashes and receipts. The [evaluation script](c9_score.slurm) also mounts the test CSV, A1 jobs 9772335–9772337, A3 reader job 9787808 and sealed C8 predictions from 9851709. Keep checkpoints and per-maze data on the cluster.

## Reading the evaluation

The [deployment](c9_live.py) gives each policy eight 42-step attempts in two successive groups, 336 total descents and 84 sequential steps. The [scorer](c9_score.py) checks matching half-panel outputs, preserves raw choices and seals all decisions before reading answers. The first draw for the three original solvers should reproduce 884, 870 and 913 exact returns.

Verify the final receipts and match the aggregate digest to the snapshot before reporting results. Inspect [generation and complete-system tests](c9_stats.py) separately. Compare the mixed roles to both homogeneous panels, the original one-solver baseline and the more expensive two-solver ensemble. Keep exact, strict and published path scores distinct. The single shared control checks the new implementation at seed 17.

The [energy replays](c9_diagnostic.py) are secondary. Interpret them only if `diagnostic_raw_reproduced` is true. An aligned replay keeps within-group energy differences while matching group means. A constant replay removes energy variation altogether. Neither changes the generators.

## Additional analysis defined while C9 was queued

Repeat the [C8 cross-draw diagnostic](c8_repeat.py) separately for each seed. Use `describe` on the first four policies in order AA, AB, BA, BB from the three verified `grade-{seed}-{draw}.npz` files. Stack `flags[:, :4]` and `choices[:, :4, 0]` along axis 1, preserving all 1,000 layouts. For each of exact and strict availability report the cross-draw effect against the mean of AA and BB, and the fresh four-start success of both roles after an A-only or B-only success. Check whether each role retains its advantage in both directions for every fit. A label like A need not represent the same strategy in different fits. This is a secondary analysis and leaves the original decision criteria unchanged.
