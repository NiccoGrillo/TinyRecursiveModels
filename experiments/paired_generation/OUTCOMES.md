# Changing the initial state produced no gain from a second history

**21 December 2026.** On [16,384 fresh generated mazes](evidence/fresh.json), the one-source and two-source generators each returned **31,976 valid paths in 32,768 decisions**, or **97.583%**. Each solver fit tied separately. The two-source policy gained 65 decisions and lost 65, with a paired difference of 0.000 percentage points [−0.067, +0.070]. The [primary test](LOCK.md) required a positive 95% lower limit and positive effects in both fits. It failed.

## What was trained

Keep four ordinary answers and their probability histories at steps 18, 30 and 42. A two-layer transformer proposes four changes to the hidden state of each of four new workers. Each worker takes one change at initialization and runs for 42 ordinary steps. The reader chooses among the eight completed grids. Each method takes 336 total solver updates and the two waves take 84 steps in sequence. The six [training runs](evidence/training.json) used 8,000 updates each.

The paired model receives two earlier records, the single model receives one twice, and the no-source model receives zero records. Training sometimes drops a source, so one-source replays are familiar to the paired model. Fixed controls spend the second wave on continuing zero through four original workers and on new ordinary starts for the rest. Starts and noise are matched within fit.

| Second wave | Strict | Available | Exact | Rescues | ms per maze |
|---|---:|---:|---:|---:|---:|
| Two earlier histories | 97.583% | 97.601% | 93.408% | 327 | 44.70 |
| One earlier history | 97.583% | 97.604% | 93.451% | 328 | 44.74 |
| No earlier history | 97.626% | 97.647% | 93.515% | 342 | 44.79 |
| Four ordinary starts | 97.595% | 97.614% | 93.503% | 331 | 44.36 |
| Two continued and two fresh | 97.620% | 97.635% | 93.613% | 338 | 44.39 |

Rescues count valid returned grids among 1,113 solver-layout pairs on which all four original attempts failed. The paired generator trailed the no-source generator by 0.043 points [−0.110, +0.024]. Its difference from the highest observed fixed policy was −0.037 points [−0.113, +0.043]. These comparisons are descriptive. All intervals resample complete layouts 20,000 times and preserve both fitted systems. Standalone timings average twelve batches of sixteen per fit. Running eight simultaneous ordinary starts took 43.44 ms per maze in the separate timing control. That control has no scored result here.

## Do recipients use both records?

On 4,452 recipients after first-wave failure, seven succeeded only with both sources relative to repeating either one or removing both. Eleven failed only with both sources. Sixty-seven failed with both and succeeded under at least one of the three substitutions. The signed interaction was −0.022 points [−0.513, +0.465]. Aligning the second record instead of shifting it improved success by 0.090 points [−0.270, +0.453]. The interventions changed individual answers without a clear net benefit.

A [separate study](../recovery_generator/OUTCOMES.md) let workers first collect six steps of their own evidence, then apply a temporary input change. The two studies also changed the training objective, cohorts and intervention space. Their accuracy difference alone cannot isolate the effect of timing.

[All methods and paired decisions](evidence/report.json) · [Evaluation jobs](evidence/eval/allocation.psv) · [Analysis](pg_report.py)
