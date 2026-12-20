# Temporary Sudoku guesses help, especially with a second view

The [registered test](PLAN.md) passed both co-primary comparisons. With
26 recurrent updates, trying two digits at the most uncertain blank beat
trying them at a random blank by **0.116 percentage points** and beat
the serial terminal board by **0.256 points**. The broader test failed.
The strongest observed policy combined two equivalent views with a pair of
temporary guesses in each. It solved 17 more puzzles net than the original
uncertainty policy, at similar measured time.

**The generated puzzles were easy for this checkpoint.** Serial reasoning
already solved 99.359% at 26 updates. Even after filtering for high CPU
search effort, serial accuracy was 99.011%. These results confirm a
small effect on new puzzles under one generator. They cannot establish
the size of the effect on Sudoku-Extreme or on a deliberately difficult
neural reasoning benchmark.

## What was independent?

The [generator](../replication/generate.cpp) randomized completed boards
and removed clues while preserving uniqueness. A [separate enumerator
check](../replication/inputs.py) certified one solution per puzzle. The
[cohort audit](cohort.json) records exclusions against 1,071,494 earlier
identifiers and additional comparisons of puzzle and solution forms.
No earlier evaluation boards were reused. This audit cannot exclude every
transformed equivalent from the released checkpoint's training.

We fixed 8,192 ordinary 26-clue puzzles and 8,192 24-clue puzzles with the
most enumerator nodes out of a pool of 32,768. We weighted both groups
equally. No checkpoint, ranker or intervention was fitted on this set.
The [earlier result](../grid_reader/OUTCOMES.md) used 32,768 puzzles held
out from reader training within a training file. Its larger gain over
serial reasoning (+1.218 points) was on a different population.

## Policies and measurements

Use the released BF16 TRM at step 16,275. Keep all original clues.
Uncertainty runs to 14 updates. At 6, 10 and 14, retain the parent and
make two copies. Pick the original blank with the smallest gap between
its top two digit probabilities. In each copy insert one of those digits
for a single update. Restore the input, update once and retain the child
board. Children never change the parent or each other. Rank all nine
intact boards by mean maximum StableMax probability over original blanks.
A success must match all 81 target entries, including clue positions.

The [other policies](policies.py) change the location, schedule or view.

* Random blank uses the same forks and local digit ranks at a uniformly
  chosen blank. Average three independent single-run success indicators
  within each puzzle. The model never chooses among those three runs.
* Archive ranks all 26 serial readings. Alternating tries one digit at
  updates 6, 8, 10, 12 and 14, alternating first and second rank. Retain
  the five parent and five child boards and the parent at 16.
* Views uses the original puzzle and one equivalent restatement for 13
  updates each, retaining all readings. The transformation permutes digits,
  bands, stacks and rows or columns within their groups, with optional
  transposition. Hybrid uses the same two views for nine updates each.
  Fork once per view at nine, keeping two parents and four children.
  Both policies map answers back before selection. These baselines exploit
  Sudoku symmetries. No selector checks validity or repairs a board.

| Policy | Updates | Dependency depth | Solved | Overall % | 26 clues % | Filtered 24 clues % | ms/puzzle |
|---|---:|---:|---:|---:|---:|---:|---:|
| Serial 16 | 16 | 16 | 16,248 | 99.170 | 99.597 | 98.743 | 5.252 |
| Serial 26 | 26 | 26 | 16,279 | 99.359 | 99.707 | 99.011 | 8.532 |
| Archive | 26 | 26 | 16,279 | 99.359 | 99.707 | 99.011 | 8.602 |
| Random blank, mean | 26 | 16 | 16,302 | 99.500 | 99.756 | 99.243 | 8.558 |
| Alternating | 26 | 16 | 16,313 | 99.567 | 99.805 | 99.329 | 8.567 |
| Two views | 26 | 13 | 16,318 | 99.597 | 99.829 | 99.365 | 8.614 |
| Uncertainty | 26 | 16 | 16,321 | 99.615 | 99.805 | 99.426 | 8.557 |
| Hybrid | 26 | 11 | 16,338 | 99.719 | 99.927 | 99.512 | 8.572 |

The [full report](evidence/report.json) records stand-alone policy timings
on one GH200. After checking replay, rotate execution order over 12
synchronized development batches of 64, including input transformations,
restoration and selection where required. Time one random realization.
The GPU executed paths sequentially. Dependency depth describes ideal
concurrency. It does not imply a measured latency advantage. Peak extra
memory ranged from 180 to 193 MB. The Sudoku stage took 1,187 seconds
including 1,123 seconds of prediction collection within shared job 9712073.

## Did the specified comparisons pass?

Differences below are whole-board accuracy in percentage points, with
two-sided 95% percentile intervals from 20,000 paired resamples of puzzles
within each group. All intervals condition on this checkpoint and the
realized random controls. The primary claim requires both lower bounds
above zero. Broad superiority additionally requires positive lower bounds
against archive, alternating, views and hybrid. Secondary intervals are
descriptive.

| Uncertainty compared with | Gains / losses | Difference [95% interval] |
|---|---:|---:|
| Random blank, co-primary | 37 / 12, 28 / 17, 39 / 18 | +0.116 [+0.049, +0.185] |
| Serial 26, co-primary | 48 / 6 | +0.256 [+0.171, +0.348] |
| Archive | 48 / 6 | +0.256 [+0.171, +0.348] |
| Alternating | 15 / 7 | +0.049 [−0.006, +0.104] |
| Two views | 33 / 30 | +0.018 [−0.079, +0.116] |
| Hybrid | 25 / 42 | −0.104 [−0.201, −0.006] |
| Serial 16, lower work | 74 / 1 | +0.446 [+0.342, +0.549] |

The three random trials solved 16,296, 16,310 and 16,300 puzzles. Against
their average, uncertainty gained 0.049 points [0.000, 0.102] on 26-clue
puzzles and 0.183 [0.057, 0.313] on filtered 24-clue puzzles. Against
serial 26 the gains were 0.098 [0.037, 0.171] and 0.415 [0.256, 0.586].
The primary decision applies to the pooled estimate. The confidence interval
against random blanks in the first group touches zero.

Hybrid beat the two-view archive by 29 wins to nine losses, +0.122 points
[0.049, 0.195], and the single-view archive by 73 to 14, +0.360 points
[0.250, 0.470]. Replacing several serial updates with forks changes both
the schedule and the candidate set. This comparison alone cannot isolate
an interaction between uncertainty and transformation.

## Which boards were found and selected?

Uncertainty found a correct board on 16,321 puzzles and selected it every
time, including all 276 mixed panels. Among the 48 gains over serial 26,
no retained parent was correct. Only a top-digit child worked for 20, only
a second-digit child for 16, and both ranks worked for 12. The 63 unsolved
panels included 54 with different boards.

Hybrid made a correct board available on 16,343 puzzles, missing five in
selection. It gained 43 available solutions and lost 21 against uncertainty,
a net 0.134 points [0.037, 0.232]. Its 41 failures of generation all had
at least two distinct boards. Two views without forks missed two available
solutions.

Two additional decompositions are **post hoc**. Among 42 hybrid wins over
uncertainty, only the transformed view contained a correct answer in 30,
only the original view in four, and both in eight. Among 29 hybrid gains
over two views without forks, neither nine-step parent was correct in 28.
These counts identify where answers appeared. No path received another
path's internal reasoning.

## Confidence and difficulty checks

Mean cell confidence ranks proposals. It is not a probability that the
whole board is correct. Of 16,327 uncertainty choices with mean cell
confidence at least 0.99, eleven were wrong. Of 16,341 such hybrid choices,
eight were wrong. The threshold is descriptive.

Choosing instead by the native halt logit gave the same 16,321 uncertainty
successes. It gained four and lost eight hybrid boards versus mean confidence.
The [native head](../../models/losses.py) uses a binary target for whole-board
correctness. As a **post hoc calibration check**, apply the sigmoid to the
winning halt logit and compare with the exact outcome of that same choice.

| Policy, selected by halt logit | Mean forecast % | Actual % | Brier score |
|---|---:|---:|---:|
| Serial 26 | 99.399 | 99.359 | 0.000566 |
| Uncertainty | 99.674 | 99.615 | 0.000735 |
| Two views | 99.642 | 99.591 | 0.000489 |
| Hybrid | 99.756 | 99.695 | 0.000757 |

The small average gaps do not establish calibration across score ranges.
Errors are rare and the logit itself was used for selection.

Median CPU node counts rose from 240 to 1,607 between groups. Serial-26
failure counts rose from 24 to 81. A **post hoc** within-group check uses
the [recorded node counts](evidence/metadata.npz). The chance that a
random failed puzzle required more nodes than a random solved puzzle,
counting ties as half, was 0.821 in the ordinary group and 0.544 in the
filtered group. Conditioning on high search effort restricts the range,
and the two groups differ in clue count as well. This evidence supports
using a separate difficulty check before treating high CPU effort as
a reliable source of neural failures.

## Reproduction

The [frozen report](report.py) checks the source, model and input hashes,
early prediction lock, counts, per-candidate correctness, confidence
choices, halt choices and unchanged parent traces. The report reproduced
byte for byte from the [saved flags](../replication/evidence/jobs/9712073/sudoku/flags.npz).
No raw puzzle, solution or test identifier is needed to reproduce the
reported comparisons. Independent regrading of all raw predictions
would require the private prediction archive. The additional diagnostics
above use the recorded candidate order, confidence and halt scores, hit
flags and node counts. They do not change the registered tests.

```bash
python -m experiments.branch_controls.report experiments/replication/evidence/jobs/9712073/sudoku --out /tmp/branch-report.json
cmp /tmp/branch-report.json experiments/branch_controls/evidence/report.json
```
