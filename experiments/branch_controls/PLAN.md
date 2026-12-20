# Does uncertainty justify two temporary guesses?

**Frozen Sudoku confirmation.** Use a released TRM checkpoint and independently
generated puzzles to test the [existing uncertainty policy](../grid_reader/PLAN.md).
The earlier study showed a gain against a 26-step serial solver and tied a trained
reader with mean confidence on 32,768 training-file puzzles. Checkpoint exposure
to those inputs was unclear. This comparison separates the effects of choosing
a site, trying two digits and looking at multiple versions of the puzzle.

## Population and timing of decisions

Use 16,384 certified-unique puzzles in the order fixed by [cohort.json](cohort.json).
The first 8,192 are generated with 26 clues. The second 8,192 have 24 clues and
were selected for high search effort by an independent CPU enumerator. Include
every puzzle in the registered cohort. No fit, policy or budget is chosen on
these results. The prediction code requires a signed-off input hash and puzzle
order and records the model, configuration and source hashes before reading
evaluation puzzles. No protected holdout or official test is involved.

The estimand weights the two generator strata equally. Selection by enumerator
nodes can favor its own search order and tie breaking. Differences between
strata mix the number of clues and the search filter. Neither stratum is a
random draw from Sudoku-Extreme. New generation removes dependence on known
training-file rows without establishing global equivalence-class disjointness
from every pretraining example. Report aggregate and both stratum estimates.

## Frozen solver and comparison

Use step 16,275, the original BF16 two-state carry, all input clues, batch 64
and exactly the specified number of full recurrent macro updates. Keep the
original raw grid including its clue predictions. No solver validity test,
grid projection, answer label, inference-time stopping or supervision enters
any choice. At a branching time select the originally blank cell whose two
largest digit probabilities have the smallest gap, unless the rule specifies
a random blank. Insert one digit for one update, then restore the original
input for another update, decoding only after restoration. Never modify the
parent. Confidence is the mean over original blanks of each cell's highest
StableMax probability. Preserve the intact prediction with highest confidence,
taking the earliest listed grid on ties.

| Policy | Generated grids considered | Updates | Dependency depth |
|---|---|---:|---:|
| Uncertainty | Parent at 6, 10, 14 and two children at each reading | 26 | 16 |
| Random blank | Same clock, local top two digits at one uniformly sampled blank per fork | 26 | 16 |
| Serial 16 | Native final grid only | 16 | 16 |
| Serial 26 | Extended final grid only | 26 | 26 |
| Archive | Best intact grid among all 26 serial readings | 26 | 26 |
| Alternating | Parent at 6, 8, 10, 12, 14, one child at each, then parent at 16 | 26 | 16 |
| Views | Original and one random equivalent puzzle for 13 steps each, all 26 readings | 26 | 13 |
| Hybrid | Original and the same equivalent puzzle for nine steps each, then a pair on each | 26 | 11 |

Alternating starts with the favorite, then tries the runner-up at the next
fork and continues alternating. Each site comes from the current parent.
The intervention schedule adapts the [earlier single-trial rival](../live_pairing/PROTOCOL.md)
to a fixed per-puzzle budget. The hybrid has two parent and four child grids.
Views and hybrid additionally use Sudoku symmetries. Independently sample a
digit permutation, band and stack permutations, row and column permutations
within those groups and an optional transpose. Map predicted digits and
coordinates back before comparison. Confidence is computed in the corresponding
view over the transformed original blanks. No search relies on a certificate.

The random-blank baseline estimates the expected result of a *single* 26-update
run. Execute it three times on each puzzle, then average the three success
indicators. Never select among repeats or pool their boards. Report all three
realizations. For batch i numbered from zero the evaluation seed is
513761 + 100i. Use offsets 0, 1, 2 for the random policies and 7 for the common
transformation. The realized views and random assignments are fixed for the
comparison. Use mean confidence for all primary comparisons. Recompute the
choices with the native halt score on the same grids as a secondary check.

## Tests and interpretation

1. The co-primary contrasts are uncertainty minus random blank and uncertainty
   minus serial 26 on whole-board exact accuracy. Require both lower 95% limits
   above zero for the combined claim. Random blanks keep the number of
   branches, intervention duration, two local digit ranks and number of
   opportunities fixed. They do change which symbols are proposed.
2. Report differences from the serial archive, alternating trials, views and
   hybrid. Require a positive lower bound against every one of these to claim
   broad superiority among the tested equal-work policies. Retain unfavorable
   results. The native 16-step output is an unequal-work anchor. Report each
   alternative regardless of the co-primary result.
3. For each pair average repeat effects within each puzzle, then resample whole
   puzzles independently within each stratum for 20,000 percentile bootstrap
   draws at seed 27611, preserving equal weighting. Show two-sided 95% limits
   conditional on this solver and test design, raw wins and losses and repeat
   denominators. A degenerate interval cannot pass. Secondary intervals are
   descriptive. Count available and missed solutions, candidate diversity,
   extra solutions from each digit rank and the effects by stratum. A better
   branch policy alone cannot establish that the copies exchanged information.

Store and hash choices and all raw predictions before opening target arrays.
For held-out accuracy only, serial endpoints reuse the corresponding archive
grids. All other policies run independently. Time stand-alone executions
starting at resident inputs through returned whole grids on one GH200.
After a separate parity warmup, rotate method order over 12 development
batches of 64 from the earlier training archive. Each timed serial anchor runs
only its required updates. Time one random realization. Charge transformations,
reads and inverse maps. Execute child branches and transformed solves in sequence.
Dependency depth therefore differs from elapsed compute. Report paired accuracy,
mean throughput, memory and elapsed cost separately.

## Comparable protocols

* The [original TRM ablation](https://arxiv.org/html/2510.04871v1#S4)
  studies the Sudoku-Extreme benchmark. We use its released 16-step horizon
  on our own independent stress test. See the [implementation](../../models/recursive_reasoning/trm.py).
* [Input-Conditioned Search, Appendix A, Table 5](https://arxiv.org/html/2610.18547v2#A1)
  also uses low-margin assignments and validity-preserving restatements. Its
  model-based Sudoku configuration permits 24 hypothesis nodes and 32 views
  with native-length rollouts. Our fixed budget uses a single additional
  view, no output projection and a fixed score. The comparison tests a
  cheap strong rival under the same recurrent work.
* [PTRM, §5.3](https://arxiv.org/html/2605.19943v1#S5.SS3) separates which
  grid the model returns from whether a correct candidate exists. Its 100
  stochastic rollouts of depth 64 differ in budget and distribution from
  these deterministic forks. Compare the diagnostics without combining
  benchmark percentages across protocols.
