# Isambard record for the 20 December experiments

See the [study design and reproduction instructions](README.md) for what each contrast measures. The studies use one GH200 per job, no more than five submitted jobs at once, counting running and pending. The user set a ten-hour limit per job with no cumulative cap. A scheduler limit is a reservation ceiling. Actual use is the sum of elapsed allocation seconds, divided by 3,600.

All roots are under the existing private TRM project allocation. The prefix for each directory below is `ph-`, and the suffix is `-54b78e0`. Use `squeue --me --all -r` and the allocation ledgers to refresh the snapshot. No monitoring service is installed.

## Follow-up at 23:47 UTC

The [replications](../replication/README.md) include all new results. Job 9712073 completed its 32 fits and both frozen comparisons. Job 9707276 completed both solver runs. The policies from the two isolated processes were byte-identical. Jobs 9716625 and 9716921 passed the temporary input audits at 1.85 and 1.93 seconds per update. Job 9716956 completed the cross-family preflight, then measured [offline copying limits](../repair_opportunity/OUTCOMES.md). See the [budget audit](../replication/evidence/budget.json) for the 13 completed jobs and five active ones. At this snapshot 19.75 GPU-hours had elapsed and open reservations could consume at most another 20.03 combined.

Active jobs 9703861, 9703863 and 9707339 have finished their first seed and are training the second. Job 9717038 is the first paired temporary input fit. Job 9717122 is half zero of the FPRM evaluation. All fresh evaluations use disjoint generated splits. Do not select any weights or thresholds from these outputs. The earlier point-in-time checklists below are historical.

## Follow-up at 22:43 UTC

The [replications](../replication/README.md) extend the campaign. [Job 9705056](../live_budget/OUTCOMES.md) confirmed early selection on the released checkpoint. The deployed short reader beat full-depth energy ranking by 1.099 points. Continuing eight failed attempts through 168 steps recovered two of 222 failed sets. Eight fresh attempts recovered 54. Job 9712073 is fitting matched controls before an independent Sudoku test. The first paired and single-history fits at seed 17 finished their 8,000 updates with identical schedule digests. Both are now on seed 53. The [training report](../paired_generation/evidence/training.json) uses natural development cases separately from enriched training. There is no fresh generation result yet.

Eight jobs have finished and five are running. Since this campaign began, [14.49 GPU-hours](../replication/evidence/budget.json) have elapsed. Open reservations allow at most another 28.87 hours combined. The user set no cumulative cap. Keep all pending and running jobs together at five or fewer. The next generation study is [locked](../recovery_generator/LOCK.md), with independent test data staged separately. Preflight each solver on a free slot before scheduling any training.

## Can old guesses help generate new ones?

**Training root** `ph-pairs-54b78e0`. Jobs 9702898 and 9702899 record the four ordinary starts on training and development examples for seeds 17 and 53. No evaluation CSV is in that root. [Audit 9703127](../paired_generation/evidence/jobs/9703127/audit.json) and [audit 9703277](../paired_generation/evidence/jobs/9703277/audit.json) passed exact source replay and finite gradient tests through all 42 steps. The 247,371-parameter generator was insensitive to source order, sensitive to removing a source and displaced the initial latent by RMS 0.60 after casting. Those are implementation checks. They say nothing about solving ability.

The two preflights took 1.17 and 1.20 seconds per training update on the final three checks. Each arm has two independent 8,000-update fits run sequentially inside an eight-hour reservation. Outputs are under `jobs/JOB/SEED/JOB`, with development results at steps 250, 2,000, 4,000, 6,000 and 8,000. Only the final moving average is eligible for the test. The locked test is in `ph-generation-test-54b78e0`, tag `eval1`, with [16,384 layouts](../paired_generation/evidence/fresh.json). Wait for all six fits, validate their identity and training schedules and run both halves per solver. Keep `private.npz` on Isambard.

## Can we spend fewer steps?

**Live root** `ph-live-54b78e0`. Jobs 9703056 and 9703057 use the two continued solvers. The released checkpoint is a distinct transfer comparison. We keep all four frozen reader seeds. [Protocol](../live_budget/PLAN.md) and [layout audit](../live_budget/evidence/fresh.json).

**Learned allocator root** `ph-value-54b78e0`. The gain model and calibration controls use identical early features and the same archived training panels as the reader. Both deployments must agree on fitted parameters. The primary metric compares the actual returned answers after executing the chosen five continuations. [Protocol](../marginal_value/VALUE.md) and [independent layout audit](../marginal_value/evidence/fresh.json).

## Does the approach transfer?

**Sudoku root** `ph-grid-54b78e0`. Job 9703656 runs two neural board readers and two scalar controls using the same fixed Sudoku TRM and panel draws. Follow the [decision rule](../grid_reader/PLAN.md). Compare both the same candidates and equal total work. The trained reader sees 32,768 training-file puzzles, then uses a distinct 4,096 for diagnostics. A further 32,768 form the [certified test](../grid_reader/cohort.json). Do not interpret this as an official leaderboard result.

The [Sudoku study](../grid_reader/OUTCOMES.md) finished in 916 seconds. The nine-choice branching policy solved 90.11% at 26 updates against serial TRM's 88.89%. Mean confidence equaled both trained selectors, each recovering all 29,526 available solutions on the same 32,768 puzzles. The paired improvement over serial is 1.218 points [1.007, 1.425]. It is a fixed-work result on an internal training-file split. The primary reader comparison tied.

## Snapshot at 21:09 UTC on 20 December

Seven jobs completed. Five are running. No jobs are waiting. The completed training caches each cover 49,152 layouts and 256 development layouts. The two solvers missed all four initial attempts on 1,802 and 1,615 training layouts. These groups are sampled repeatedly in training, so an accuracy gain there would not estimate population performance.

The [two-solver live Maze test](../live_budget/OUTCOMES.md) gave 98.404% strict success for selective continuation versus 98.520% for full depth. Throughput rose 1.73–1.76×. The −0.116 percentage point difference [−0.172, −0.064] missed the planned accuracy threshold. Sixteen short starts took 88.2 ms against 102.0 ms and reached 98.340%. The accuracy gap is inconclusive. The clearest gain came from better selection on the same full archive, +1.761 points over energy.

| Job | Purpose | Verified progress | Approximate completion, UTC |
|---|---|---|---|
| 9705056 | Frozen readers on original released EBR | [Live](../live_budget/evidence/jobs.txt), past 2,560 of 8,192 layouts | 22:05 on 20 Dec |
| 9707276 | Learned continuation value and matched controls | [First policy](../marginal_value/evidence/jobs/9707276/17/9707276/policy.json) frozen, [preflight](../marginal_value/evidence/jobs/9707276/17/9707276/audit.json) passed and test collection started | Roughly 23:00–01:00 across 20–21 Dec |
| 9703861 | Two source histories | [3,600 updates](../paired_generation/evidence/jobs/9703861/17/9703861/progress.jsonl), first fit | 01:15 on 21 Dec |
| 9703863 | Matched repeated single history | [3,600 updates](../paired_generation/evidence/jobs/9703863/17/9703863/progress.jsonl), first fit | 01:15 on 21 Dec |
| 9707339 | Same generator without histories | [200 updates](../paired_generation/evidence/jobs/9707339/17/9707339/progress.jsonl), first fit | 02:30 on 21 Dec |

The timing estimates project the observed update rates and include both seeds in each training allocation. The allocator estimate is less certain, since its workload varies with how many distinct sets of five the policies select. These are forecasts. Each progress file is a snapshot of the remote train.jsonl. At step 2,000 the paired generator solved 251 of 256 development layouts and the single-source model 252. Only seven examples lacked a valid original answer among the first four starts. The main generation result remains open.

The [training ledger](../paired_generation/evidence/allocation.psv), [live ledger](../live_budget/evidence/allocation.psv), [allocator ledger](../marginal_value/evidence/allocation.psv) and [Sudoku ledger](../grid_reader/evidence/allocation.psv) total **7.06 GPU-hours elapsed**, including active jobs. The active jobs have at most 34.32 GPU-hours left inside their existing limits. These ceilings are not expected consumption. The largest job reservation is eight hours. No cumulative quota was specified.

### Resume here

1. Check the five IDs with Slurm. Read the actual latest lines of each fit under its numeric subdirectory. Save fresh accounting for every study including unsuccessful runs. The two-seed allocator runs under `jobs/9707276/17/9707276` then `jobs/9707276/53/9707276` in the value root. Its launcher is [dualvalue.slurm](dualvalue.slurm). Both evaluations must finish before reporting.
2. Collect the [live outcomes](../live_budget/OUTCOMES.md) from 9705056 and run the complete report. Verify byte-equivalent main results to [continued.json](../live_budget/evidence/continued.json) after parsing. Follow the [independent allocator audit](../marginal_value/README.md) to compare gain against risk.
3. Require all six 8,000-step checkpoints. From the independent test root, export `TRAIN_ROOT` pointing to the training root and set `PH_SIF` to the project image. Use `bash src/eval1/evaluate.sh eval1 SEED PART 9703861 9703863 9707339` for each seed (17, 53) and part (first, last). These four tests have **not** been submitted. The script copies frozen final artifacts only after training completes. Continue to count all active and queued jobs before each submission. Follow [the lock](../paired_generation/LOCK.md) and report the full-distribution and conditional contrasts separately.
