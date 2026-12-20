# Confirming live allocation against depth, error risk and width

This is a new held-out evaluation of a fixed system. The earlier marginal-value
run motivated the hypothesis and the 0.10 percentage point tolerance. It did
not win against failure risk. None of its test outcomes enter these estimates.

## What changes under a fixed deployment

Each continued Maze EBR (17 or 53) runs with one frozen individual reader
(9,600 updates, job 9682669). Repeat for all four readers. The unit returned
is an intact candidate grid. There is no voting across fits, reranking with a
game rule or retraining. Job 9707276 supplies the same serialized coefficients
for both solvers. The worker pins reader, policy, source and CSV digests. Both
solvers face the same 8,192 new generated Maze layouts in their original order,
in 512 batches of 16. Generation seed 8056631 excludes 242,712 layouts and
official data as recorded in fresh.json. No official benchmark score is implied.

| Method | Starts | Read clocks | Solver descents per layout | Grids read per layout |
| --- | ---: | --- | ---: | ---: |
| short | 8 | 42 | 336 | 8 |
| full | 8 | 42, 84, 168 ranked together | 1,344 | 24 |
| gain | 8 | 42, then all three for 5 of 16 | 651 | 15.5 |
| risk | 8 | 42, then all three for 5 of 16 | 651 | 15.5 |
| wide16 | 16 | 42 | 672 | 16 |
| wide18 | 18 | 42 | 756 | 18 |

Both adaptive methods choose after a separate eight-candidate reader call.
Let r be the forecast of a wrong early return, u of a rescue conditional on a
wrong return, and h of a regression conditional on a correct one. Gain orders
by r u − (1 − r) h and risk by r. Frozen logistic regressions see the same 20
early features, including calibration, energy and disagreement. Each policy
takes the five highest priorities per batch, breaking ties by input order.
Those five carry the original eight latents through steps 43–168. The other
eleven keep their early choice. All routes are fixed before executing any
continuations. Accuracy collection shares the prefix and exactly equal subsets
only. Compact runs use actual batches of five. Full-depth substitution is an
offline numerical diagnostic.

Draw roots are 111000017 and 111000053. Batch i, starting at zero, adds 100i.
Legacy width-eight random streams retain their packed shape, including for
compact tails where rows are gathered after random draws. Wide controls reuse
the draws and append eight starts at offset 10, then two at offset 20. Both
wide controls execute all their starts simultaneously using the same 30-step
and 12-step packing convention as the short control. Kernel changes may affect
results. Count changed grids across the shared draws and compact answer changes
against full-depth replay. On development, check native solver and previous
policy parity and standalone answers for all readers before benchmarking.

## Locked decisions

The primary outcome is strict shortest-path accuracy of the returned grid.
An accepted path must also preserve every supplied symbol except empty cells
marked as path. The historical evaluator and exact reference agreement are
secondary diagnostics. These mazes have multiple shortest paths. Availability
means any admissible candidate succeeds under the specified metric. Grid
padding is excluded. No target is used to make a decision. Seal choices,
scores and private grids before extracting references for offline scoring.

1. Confirm practical efficiency only if the lower end of the paired two-sided
   95% interval for gain minus full is above −0.10 percentage points, gain uses
   at most half the solver descents, and standalone gain throughput is at least
   1.5 times full on **each** solver. The throughput criterion uses measured
   totals on the timed blocks. Report paired timing intervals as well.
2. Conditional on the primary pass, test gain minus risk, gain minus wide16
   and gain minus wide18 for strict accuracy superiority as a single family.
   Require a positive lower bound on each claimed contrast using Bonferroni
   two-sided 98⅓% intervals, plus positive mean changes for each solver and
   each reader separately, averaging over the other axis. Report all three
   regardless of outcome, with nominal 95% intervals. Failure to establish
   superiority does not prove equivalence. Risk tests the value of the two
   additional conditional forecasts. Width uses slightly more solver work
   and can nevertheless run faster. Compare measured time and peak memory
   alongside accuracy before making any deployment recommendation.
3. All other contrasts, availability, recorded corrections, losses, seed
   patterns, clock use and trade-offs are descriptive. No selection among
   alternative policies or margins using these layouts.

Average the eight paired deployments equally within each batch. Bootstrap
512 whole batches with replacement 20,000 times (seed 27611) for percentile
intervals. Keep each batch together across every method, solver and reader.
A constant observed difference has no estimated interval and cannot pass an
interval criterion. Intervals describe layout-batch variability conditional
on these fixed models and experimental conditions.

## Systems accounting

On each GH200, after warmup, independently run all six standalone methods on
24 matched batches of 16 development inputs, rotating order and reader so that
each (first method, reader) combination occurs once. Draws start at the solver
root plus 110000, stride 100. Synchronize before and after each run. Include
embedding, generation of noise, compacting and restoring row order, forecasting,
reading and answer selection. Only risk can skip the two conditional regressions.
Use total returned layouts divided by total elapsed time. Resample paired timing
blocks for each solver separately. Report peak PyTorch allocated bytes and the
increment above the common resident models, including all four readers in the
resident base. These measures exclude I/O, allocator reservations and unrelated
device memory. The shared collection peak and runtime are separate diagnostics.
This tests throughput for batches of 16. It does not measure isolated request
latency, queueing or variability across independent machines.
