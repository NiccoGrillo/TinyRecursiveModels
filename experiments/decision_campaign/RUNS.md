# Isambard record for the 20 December experiments

See the [study design and reproduction instructions](README.md) for what each contrast measures. The studies use one GH200 per job, no more than five submitted jobs at once, counting running and pending. The user set a ten-hour limit per job with no cumulative cap. A scheduler limit is a reservation ceiling. Actual use is the sum of elapsed allocation seconds, divided by 3,600.

All roots are under the existing private TRM project allocation. The prefix for each directory below is `ph-`, and the suffix is `-54b78e0`. Use `squeue --me --all -r` and the allocation ledgers to refresh the snapshot. No monitoring service is installed.

## Can old guesses help generate new ones?

**Training root** `ph-pairs-54b78e0`. Jobs 9702898 and 9702899 record the four ordinary starts on training and development examples for seeds 17 and 53. No evaluation CSV is in that root. [Audit 9703127](../paired_generation/evidence/jobs/9703127/audit.json) and [audit 9703277](../paired_generation/evidence/jobs/9703277/audit.json) passed exact source replay and finite gradient tests through all 42 steps. The 247,371-parameter generator was insensitive to source order, sensitive to removing a source and displaced the initial latent by RMS 0.60 after casting. Those are implementation checks. They say nothing about solving ability.

The two preflights took 1.17 and 1.20 seconds per training update on the final three checks. Each arm has two independent 8,000-update fits run sequentially inside an eight-hour reservation. Outputs are under `jobs/JOB/SEED/JOB`, with development results at steps 250, 2,000, 4,000, 6,000 and 8,000. Only the final moving average is eligible for the test. The locked test is in `ph-generation-test-54b78e0`, tag `eval1`, with [16,384 layouts](../paired_generation/evidence/fresh.json). Wait for all six fits, validate their identity and training schedules and run both halves per solver. Keep `private.npz` on Isambard.

## Can we spend fewer steps?

**Live root** `ph-live-54b78e0`. Jobs 9703056 and 9703057 use the two continued solvers. The released checkpoint is a distinct transfer comparison. We keep all four frozen reader seeds. [Protocol](../live_budget/PLAN.md) and [layout audit](../live_budget/evidence/fresh.json).

**Learned allocator root** `ph-value-54b78e0`. The gain model and calibration controls use identical early features and the same archived training panels as the reader. Both deployments must agree on fitted parameters. The primary metric compares the actual returned answers after executing the chosen five continuations. [Protocol](../marginal_value/VALUE.md) and [independent layout audit](../marginal_value/evidence/fresh.json).

## Does the approach transfer?

**Sudoku root** `ph-grid-54b78e0`. Job 9703656 runs two neural board readers and two scalar controls using the same fixed Sudoku TRM and panel draws. Follow the [decision rule](../grid_reader/PLAN.md). Compare both the same candidates and equal total work. The trained reader sees 32,768 training-file puzzles, then uses a distinct 4,096 for diagnostics. A further 32,768 form the [certified test](../grid_reader/cohort.json). Do not interpret this as an official leaderboard result.

The [Sudoku study](../grid_reader/OUTCOMES.md) finished in 916 seconds. The nine-choice branching policy solved 90.11% at 26 updates against serial TRM's 88.89%. Mean confidence equaled both trained selectors, each recovering all 29,526 available solutions on the same 32,768 puzzles. The paired improvement over serial is 1.218 points [1.007, 1.425]. It is a fixed-work result on an internal training-file split. The primary reader comparison tied.

## Snapshot at 19:47 UTC

The two training caches finished after 1,146 and 1,140 seconds. All four initial starts failed on 1,802 and 1,615 of the 49,152 training layouts, respectively. Each update samples two of those failures, one mixed set and one unrestricted layout with replacement. The oversampling makes training accuracy unsuitable for estimating deployment success.

Job 9703861 trains the paired model and 9703863 trains the matched single-source model. Both were queued as of this snapshot. Job 9703656 was queued for Sudoku. Both continued-solver live evaluations passed their standalone parity checks and were recording outcomes. Next issue the released solver transfer run, the no-source training control and both allocator jobs as slots become available.

The [training ledger](../paired_generation/evidence/allocation.psv), [live ledger](../live_budget/evidence/allocation.psv) and [Sudoku ledger](../grid_reader/evidence/allocation.psv) add to 1.15 GPU-hours elapsed including running jobs. Remaining active and pending job ceilings totaled 28.51 GPU-hours. No further work had been submitted at this snapshot.
