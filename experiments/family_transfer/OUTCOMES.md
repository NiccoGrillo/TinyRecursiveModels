# Does the same reader work with a different solver?

**Yes, for selecting valid shortest paths.** An energy-free reader trained on EBR outputs selected a valid shortest route in **99.838%** of decisions on 8,192 new generated mazes using FPRM. The best of eight fixed rules reached **97.449%** using the same eight proposals. The difference was **+2.390 percentage points [2.072, 2.716]**. All eight [prespecified comparisons](PLAN.md) passed, including the sign check on each of four reader fits. The conclusion reverses for agreement with a single supplied reference when comparing to the untransformed view. The specific target matters.

## What was transferred

The [reader training](../reader_challenge/PLAN.md) used 16,384 EBR training panels and correctness labels. We took the four final readers trained without EBR energy. No FPRM examples entered reader fitting. Each deployment applies just one reader to all eight grids. It sees the original puzzle, a decoded candidate and the fixed early clock. It gets neither a route checker nor FPRM's latent state, energy, logits or confidence. It can only choose a grid that already exists.

Apply the released FPRM checkpoint to the same maze under four rotations with and without reflection. Independent initial states accompany the views. Run all eight together, undo each coordinate transform and preserve every proposed symbol. The primary panel consists exclusively of the eight 400-step outputs. None of the 512 batches halted early. Each layout therefore used 3,200 recurrent updates at the primary horizon. The 100-step comparison uses just the eight readings taken at 100. It cannot draw from later proposals.

## New layouts, fixed weights

| Selection among identical proposals | Strict at 100 | Strict at 400 | Missed at 400 | Reader gain at 400 in points [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Any available, with hindsight | 99.841% | 99.866% | 0 |  |
| Untransformed view | 91.858% | 92.261% | 623 | +7.578 [7.016, 8.139] |
| Mean confidence | 96.289% | 96.216% | 299 | +3.622 [3.220, 4.037] |
| Mean log confidence | 96.277% | 96.216% | 299 | +3.622 [3.220, 4.037] |
| Weakest confidence | 95.898% | 95.813% | 332 | +4.025 [3.607, 4.453] |
| Q halt logit | 95.813% | 95.801% | 333 | +4.037 [3.607, 4.486] |
| Smallest residual | 94.482% | 93.787% | 498 | +6.052 [5.554, 6.552] |
| Most frequent grid | 97.144% | 97.070% | 229 | +2.768 [2.411, 3.131] |
| Medoid | 96.802% | 97.180% | 220 | +2.658 [2.325, 3.009] |
| Consensus over aligned probabilities | 97.144% | 97.449% | 198 | +2.390 [2.072, 2.716] |
| Learned counts only | 94.043% | 95.349% | 370 / 370 / 370 / 370 | +4.489 [4.034, 4.956] |
| Spatial reader without explicit counts | 98.108% | 98.141% | 82 / 176 / 222 / 85 | +1.697 [1.483, 1.917] |
| **Spatial reader with counts** | **99.817%** | **99.838%** | 4 / 4 / 0 / 1 |  |

Misses count layouts with a correct proposal where the policy returned an incorrect one. Deterministic rules are counted once. Learned methods show misses in seed order 17, 53, 79, 107 and use equal weights for percentages. Resample 512 complete batches of 16, always pairing all four fits, for 20,000 percentile replicates. These intervals describe variation over layouts conditional on weights and draws. Identity and learned ablations are descriptive. See [all scores and paired gains and losses](evidence/report.json).

**Why the difference is large.** At 400, eleven layouts had no valid answer. Of the 8,181 with a valid answer, consensus overlooked 198. Each reader recovered all 198 and displaced respectively 4, 4, 0 and 1 other correct answers. Across the four fits there were nine overlooked solutions in 32,724 opportunities. Counts alone miss 370 per fit. Removing explicit counts also costs accuracy. This is evidence for useful joint information from the grid and the count features. It cannot establish that the trained reader computes a particular algorithm.

## Could a switch between existing rules do the same thing?

For each maze, give a hypothetical chooser the correct answer key. Allow it to select any of the grids **returned** by the eight fixed rules. This is a deliberately generous test of switching between rules. Each rule has already reduced the eight proposals to one output.

| Valid proposals out of eight at 400 | Layouts | Consensus solves | Best possible switch solves | Each reader solves |
| --- | ---: | ---: | ---: | ---: |
| 1 | 29 | 1 | 11 | 29 |
| 2 | 49 | 2 | 31 | 49 |
| 3 | 95 | 23 | 88 | 95 |

Across all 8,192 layouts, that chooser could solve 8,136 (99.316%). Each reader recovered all 45 available solutions outside this set, while overlooking 4, 4, 0 and 1 other solutions. Adding the original view as a ninth choice still left 33 of the 45 out of reach. This [exploratory analysis](evidence/selector_union.json) rules out switching among those outputs as a complete explanation. A new combination of their scores or a simpler validity model might still work. We selected this question after inspecting the results. Rebuild with `python -m experiments.family_transfer.selector_union --out /tmp/selector_union.json`.

## What it means to solve the maze

The [primary grader](../prefix_memory/metrics.py) checks for a simple shortest path, preserving every symbol except the blank cells marked as path. Every [layout](evidence/fresh.json) has at least 48 shortest routes. Matching the supplied path is a different target. At 400, the untransformed proposal matched it **86.475%** of the time and the reader selected it **24.673%** of the time. The eight orientations produced 7,084, 8, 0, 13, 6,760, 11, 0 and 10 exact matches respectively. Yet each yielded between 7,509 and 7,558 valid shortest paths. These counts are consistent with orientation-dependent tie breaking. They do not prove why the solver prefers a route.

Across all four fits, 20,770 of the 20,774 exact matches lost relative to the original view were replaced by other valid shortest routes. The original view and its left-right mirror alone contained all 7,654 panels where any view matched the reference. At 400, the nine avoidable strict errors fell on just six layouts. The chosen mistake was always unique among the eight answers and consensus would have avoided all nine. This is a retrospective finding. We did not add an exception to the ranking rule.

In the [exploratory cross-horizon comparison](evidence/diagnostic.json), the reader at 100 already beat probability consensus at 400 by 2.368 points [2.054, 2.692]. The reader's own change from using the shorter horizon was −0.021 points [−0.061, 0.009]. This interval cannot establish equivalence. Rebuild with `python -m experiments.family_transfer.diagnostic --out /tmp/transfer.json`.

The change of solver preserves the alphabet, puzzle type and size. Views use known grid symmetries and a different random initialization. We did not isolate their separate contributions. The 400-step cap is shorter than the released configuration. This study measures selection on generated Maze with a fixed set of eight proposals. It cannot establish official benchmark performance, cross-task transfer or communication during generation.

## Time and audit

Jobs 9717122 and 9719749 took 2,385 and 2,357 allocated GH200 seconds. The common run recorded 4,610.35 seconds in generation and overhead, 23.86 seconds evaluating all selectors at both horizons, and 3.25 GB peak allocated PyTorch memory. The two jobs shared no outcome-dependent decisions. This is measurement of combined collection. No standalone speedup follows. The [ledger](evidence/allocation.psv) also includes the 71-second preflight. The [frozen protocol](PLAN.md) gives checkpoint provenance and the reproduction command.
