# Selective depth passed the efficiency test on fresh generated mazes

**21 December 2026.** Giving five mazes in each batch of sixteen extra steps returned a valid shortest route on **98.370%** of decisions, versus **98.372%** for giving every maze extra steps. It used **48.44%** of the solver updates. Throughput rose by **1.707× and 1.759×** on the two solver fits. The [registered efficiency test](PLAN.md) passed all three conditions. The result also supports a narrower claim about search. Extra depth for selected mazes beat two wider searches on accuracy, although those searches were faster. The data leave the choice between the two learned priority rules open.

## What ran

On each of [8,192 new generated mazes](evidence/fresh.json), start eight attempts from a continued EBR checkpoint. Use one fixed reader to choose an answer at step 42. A frozen forecast estimates the probability of repairing a mistake minus the probability of spoiling a correct answer. Give the five highest estimates in each batch extra steps. Run this smaller batch through step 168 and let the reader choose among all 24 answers from steps 42, 84 and 168. Keep the early answer for each of the other eleven mazes.

Two solver fits and four reader fits give 65,536 paired decisions. Each deployment uses one reader. The strict metric requires a shortest route with all other input cells preserved. The exact metric compares every cell to a single reference. Every maze in this sample admits multiple shortest paths. This is a generated evaluation, separate from the official benchmark.

| Policy | Mean solver updates | Strict | Exact | Available | ms per maze | Peak GB |
|---|---:|---:|---:|---:|---:|---:|
| Eight starts at 42 | 336 | 97.340% | 93.620% | 97.357% | 44.04 | 2.98 |
| Continue five by gain | 651 | 98.370% | 94.292% | 98.389% | 101.31 | 2.98 |
| Continue five by risk | 651 | 98.361% | 94.263% | 98.380% | 100.89 | 2.98 |
| Sixteen starts at 42 | 672 | 98.090% | 94.054% | 98.120% | 86.50 | 5.89 |
| Eighteen starts at 42 | 756 | 98.190% | 94.127% | 98.224% | 97.74 | 6.47 |
| Eight starts at 168 | 1,344 | 98.372% | 94.298% | 98.389% | 175.55 | 3.04 |

The [report](evidence/report.json) records stand-alone times on paired development blocks on one GH200 per solver. Time per maze measures batch throughput at batch size 16. Peak allocated memory takes the larger of the two measurements. The confidence intervals for the two speed ratios are [1.703, 1.710] and [1.757, 1.760]. Neither inference times nor scores from the earlier discovery cohort enter this comparison.

## Which conclusions passed

Compared with full depth, the selective policy gained four decisions and lost five. The change was −0.0015 percentage points, with a paired 95% interval [−0.0198, +0.0168]. The lower bound clears the prespecified −0.10 point margin. Relative to stopping at 42, the five continuations corrected 681 decisions and spoiled six. Twelve decisions still missed an available valid answer. Repeated decisions share layouts and draws. We resampled 512 whole batches of 16 mazes 20,000 times, preserving all fits within each batch.

After the primary pass, the secondary family required a positive 98⅓% lower limit and positive means for every reader and every solver. Differences below are for expected gain minus each alternative in percentage points.

| Comparator | Gains / losses | Difference | Nominal 95% interval | Adjusted 98⅓% interval | Passed |
|---|---:|---:|---:|---:|---|
| Error risk | 6 / 0 | +0.0092 | [+0.0015, +0.0198] | [0.0000, +0.0229] | No |
| Sixteen starts | 388 / 204 | +0.2808 | [+0.1343, +0.4303] | [+0.1053, +0.4654] | Yes |
| Eighteen starts | 357 / 239 | +0.1801 | [+0.0351, +0.3281] | [+0.0046, +0.3632] | Yes |

Risk and gain shared 19,272 of 20,480 continuation choices. Two reader averages tied. The [separate one-slot replay](SLOTS.md) also fell short. Gain reached 98.126% against 98.105% for risk, a difference of +0.0214 points [−0.0229, +0.0671]. The [replay](evidence/slots.json) substitutes full-batch endings and has no live timing. A new experiment should test which puzzles still benefit from depth after stronger short proposals and editing.

[Jobs](evidence/allocation.psv) · [Evaluation](report.py) · [Forecasts](../marginal_value/VALUE.md) · [Replay calculation](slots.py)
