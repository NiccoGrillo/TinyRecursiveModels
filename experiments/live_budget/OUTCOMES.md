# Live execution on two continued Maze solvers

**The reader helps choose an answer. Its score is a less convincing guide to where we should spend time.** On the same full set of guesses, the learned reader beat minimum energy by 1.761 percentage points [1.538, 1.991]. Extending the five lowest-scoring puzzles in a batch of sixteen improved on stopping early. It used 48.44% of full solver work, but fell short of the [planned accuracy target](PLAN.md). Sixteen independent short attempts were faster at similar accuracy.

## Main test

Jobs 9703056 and 9703057 completed on 20 December 2026. Each used one GH200 and a separate continued solver. Run each of four fixed individual readers separately on both solvers. Average all eight deployments on the same [8,192 new generated mazes](evidence/fresh.json). Strict success requires a valid shortest route and preservation of the rest of the maze. Exact success requires the specific reference route. The two can differ here. Every row below uses the learned reader for final selection, including energy routing.

| Policy | Mean solver updates | Any strict | Selected strict | Exact | ms per maze |
|---|---:|---:|---:|---:|---:|
| Eight starts at 42 | 336 | 97.675% | 97.649% | 93.523% | 44.3 |
| Four starts to 84 | 336 | 97.534% | 97.525% | 93.562% | 46.3 |
| Eight starts to 84 | 672 | 98.291% | 98.253% | 94.012% | 89.3 |
| Sixteen starts at 42 | 672 | 98.370% | 98.340% | 93.987% | 88.2 |
| Extend five by energy | 651 | 98.395% | 98.360% | 94.012% | 101.5 |
| Extend five by reader | 651 | 98.434% | 98.404% | 93.956% | 102.0 |
| Eight starts to 168 | 1,344 | 98.560% | 98.520% | 94.141% | 178.0 |

For adaptive runs, begin with eight attempts per maze. Choose five mazes at step 42, move their 40 states into a compact batch, continue them for 126 more steps and use the reader again. The eleven other outputs remain fixed. On average, each puzzle costs 336 + (5/16) × 8 × 126 = 651 descents. The longest dependency chain is still 168 descents. That matters for latency.

## The locked decision

| Reader routing minus rival | Strict change, percentage points | Paired 95% interval | Gains | Losses |
|---|---:|---:|---:|---:|
| Full depth with same reader | −0.116 | [−0.172, −0.064] | 10 | 86 |
| Energy routing | +0.044 | [−0.023, +0.114] | 80 | 51 |
| Sixteen starts at 42 | +0.064 | [−0.070, +0.198] | 265 | 223 |
| Eight starts to 84 | +0.151 | [+0.075, +0.232] | 151 | 52 |
| Eight starts at 42 | +0.755 | [+0.618, +0.899] | 498 | 3 |

The **primary comparison failed its accuracy criterion**. The design required a lower bound above −0.10 percentage points, together with at most half the work and at least 1.5 times the throughput. The mean losses by solver were 0.146 and 0.085 points. The comparison with energy routing changed sign across solvers (−0.012, +0.101). We cannot attribute the efficiency gain to learned prioritization. Against full depth the exact-reference gap was −0.185 points [−0.299, −0.075].

Each interval resamples 512 complete original batches 20,000 times at fixed trained weights. Gains and losses count decisions out of 65,536, with each layout repeated across fits. The primary and priority comparisons were fixed in advance. Other contrasts are descriptive. Confidence intervals condition on these fits. The third, released-checkpoint run is a separate transfer test.

## Physical time and memory

Across 28 warmed, synchronized development batches of sixteen per solver, the ratio of mean full to mean reader-routed time was 1.7316 [1.7307, 1.7327] on solver 17 and 1.7596 [1.7504, 1.7655] on 53. These include the solver, noise, extractions, selection, compacting and output assembly from device-resident inputs. Tail batch times at the 95th percentile were 1.647 and 1.627 seconds for reader routing, against 2.851 and 2.856 seconds for full execution. We did not measure single-request service or external queueing.

Increasing width to sixteen was faster than adaptive continuation on both solvers, with higher incremental peak memory, 5.80 versus 2.90 GB. It uses 672 descents, 21 more than the adaptive policy. The accuracy difference is unresolved. A future latency-matched comparison should also time nearby fixed widths. The simultaneous policy is a strong practical comparator where memory permits.

## What survives?

* **Selection replicated.** On identical early candidates, reader minus energy was +1.585 points [1.390, 1.787]. Even the short reader beat archive energy at full depth by 0.890 [0.685, 1.099]. Those methods use different amounts of supervision.
* **Execution mattered slightly.** Rescoring a full-size replay under the same reader routes yielded 98.398% versus 98.404% in actual compact runs. The early choices and routes agreed exactly. Four repeated decisions changed from strict failures to successes, none the other way.
* **Future work.** [Learn the value of continuing](../marginal_value/VALUE.md) and compare with calibrated failure risk under the same budget. Separately [test whether earlier attempts can help generate a new solution](../paired_generation/LOCK.md). Even the short reader missed only 17 available strict answers in 65,536 decisions.

[Main report](evidence/continued.json) · [Ledger](evidence/allocation.psv) · [Precommitted protocol](PLAN.md) · [Scoring code](report.py)

Rebuild the main comparison from the two completed jobs with `python -m experiments.live_budget.continued --out /tmp/continued.json`. The output is the main section of the combined report. Run `python -m experiments.live_budget.report --out /tmp/report.json` once the separate released EBR run and its accounting record have been collected.
