# A small spatial reader can choose nearly every available Maze solution

**20 December 2026.** The most reliable pattern was the gain from seeing where symbols occur. A reader using only 3 × 3 patches, counts and energy beat the same scalar inputs alone by **1.026 percentage points** [0.919, 1.138]. The larger multiscale reader beat the patch reader by **0.402 points** [0.353, 0.454] on average. **The prespecified superiority test failed.** One of the four patch fits slightly outperformed its paired larger reader. An energy-free multiscale reader overlooked only four available answers in 131,072 decisions.

## What the experiment measures

Each frozen energy-based solver made eight attempts at each maze, stopping at 42 steps. Every selector returned one intact grid from those same eight. Strict success means finding any shortest path while preserving the original maze. Exact success means matching the specific reference route. [Every layout here has multiple shortest paths](../history_control/evidence/fresh.json). The supplied shortest-path flag agreed with strict on every selected grid.

The [protocol](PLAN.md) reused the [earlier study's](../history_control/OUTCOMES.md) 16,384 layouts. Two solver seeds produced 32,768 panels. Of these, 787 had no solution, 28,334 had eight correct candidates and **3,647 were mixed**. Only the mixed panels let the selector affect strict accuracy. Four reader seeds per solver gave 14,588 mixed decisions and 131,072 total decisions per method. Deterministic controls repeat across reader seeds. Each deployment uses one reader.

The new fits used the original training panels, correctness labels, optimization schedule and 9,600 updates. The per-step draw hashes matched the original fits. Replaying the original reader reproduced every previous slot choice. Intervals resample whole layouts 20,000 times, preserving all solver and reader pairings. They describe uncertainty over layouts conditional on these fits. The earlier results helped motivate these controls, making this a diagnostic on reused data.

## Which evidence was useful?

| Decision rule | Strict | Strict on mixed panels | Missed available answers | Exact |
|---|---:|---:|---:|---:|
| Minimum energy | 96.149% | 86.976% | 1,900 | 92.795% |
| Most frequent intact answer | 96.246% | 87.853% | 1,772 | 93.094% |
| Learned energy calibration | 96.149% | 86.976% | 1,900 | 92.795% |
| Symbol count changes | 91.360% | 43.954% | 8,176 | 89.471% |
| Counts and energy | 96.158% | 87.058% | 1,888 | 92.796% |
| Plus all input–output symbol pair counts | 96.169% | 87.161% | 1,873 | 92.809% |
| Counts, energy and 3 × 3 patches | 97.184% | 96.278% | 543 | 93.494% |
| Multiscale with counts and energy (`private`) | 97.586% | 99.890% | 16 | 93.771% |
| Multiscale without energy | **97.595%** | **99.973%** | **4** | 93.548% |
| Multiscale without explicit counts | 96.951% | 94.180% | 849 | 93.245% |
| Multiscale without either scalar channel | 97.448% | 98.650% | 197 | 93.455% |

The strict ceiling was **97.598%**. The calibrated energy model picked exactly the same slots as minimum energy. Giving the scorer all 36 input–output symbol pair counts still left it 1.015 points [0.906, 1.127] behind the patch model. The latter improved over the counts-and-energy scorer on every reader seed. Even the multiscale model with neither scalar channel gained 1.299 points [1.162, 1.442] over minimum energy.

The [patch model](challengers.py) sees the input and candidate together. A 3 × 3 convolution followed by two pointwise projections produces eight local responses. Their means, maxima and minima summarize the entire board. This can detect a rare local defect anywhere and combine it with a global count. The [multiscale model](../answer_archive/reader.py) also encodes 3 × 3 and 7 × 7 candidate averages, broadcasts an average learned representation to every cell, and applies several spatial layers before pooling. Both score each answer independently. The comparison changes capacity and optimization as well as spatial context. It establishes no requirement to communicate across trajectories.

## Why the patch result matters

The full reader gained 531 strict decisions and lost four against patch. Its average advantage was +0.426 and +0.378 points for the two solvers. Lower confidence limits were positive against all five small learned controls. The [decision rule](PLAN.md#prespecified-analysis) also required a positive difference for **each reader seed** against patch. The individual fits show why that condition mattered.

| Reader seed | Patch dev hits out of 503 available | Patch misses | Full misses | Energy-free misses | Full minus patch, points |
|---:|---:|---:|---:|---:|---:|
| 17 | 499 | 297 | 0 | 2 | +0.906 |
| 53 | 503 | 1 | 4 | 1 | −0.009 |
| 79 | 502 | 92 | 1 | 0 | +0.278 |
| 107 | 502 | 153 | 11 | 1 | +0.433 |

Each miss column covers 31,981 solver-layout panels with some correct candidate. At seed 53 patch alone solved three additional panels. The paired full reader had no compensating wins. That difference is small, with a descriptive interval of [−0.021, 0.000] points for full minus patch. Patch 53 and full 79 even had identical strict outcomes on every panel. This cross-seed check was exploratory.

Patch 53 was already the only patch fit to reach the development ceiling at both 7,200 and 9,600 updates. A rule choosing the highest final development score would have selected it without inspecting test labels. Conversely, dropping the weakest patch fit, seed 17, still leaves a +0.234 point [0.195, 0.274] average advantage for full. These checks suggest a difference in how reliably training finds a good solution. Four fits cannot settle how often a new patch fit will succeed. The primary analysis kept every fit.

This matters for a practical control. Patch had 11,280 parameters versus 44,260, trained in about 53 versus 107 seconds per fit, and took 0.079 versus 0.131 ms per maze for selection. Two patch fits cost roughly one full fit here. Selection timings cover resident inputs through returning a grid over 44 synchronized batches of 16 on one GH200. All methods also incur the same 336 solver descents. The selector timing alone gives no end-to-end speedup estimate.

## What removing energy changed

With explicit counts present, retraining without energy gained 16 strict decisions and lost four against full, **+0.0092 points** [0.0023, 0.0160]. Seed 107 supplied ten of the twelve net gains. An exploratory calculation without that seed yields +0.0020 points [−0.0031, 0.0071]. The defensible conclusion is that this reader can work without solver energy. Evidence that removing it generally improves accuracy is weak.

The effect depends on what else the reader sees. With explicit counts disabled, removing energy improved average strict success by **0.497 points** [0.423, 0.573]. The energy-equipped model in that comparison missed 126, 140, 103 and 480 available solutions by reader seed. Removing the direct count inputs still leaves learned spatial averages that can encode frequency. The order of duplicate handling changes as well. Energy-equipped readers retain the lowest-energy copy of each grid. Energy-free readers keep the earliest copy. This can change the training clock attached to a repeated answer. The comparison includes retraining under that convention.

Slot changes overstate how often the answer changed. Full and energy-free picked different indices 110,880 times. In **104,633** of those decisions both exactly matched the reference, proving that the indices identified copies of the same grid.

The reference metric actually **favored full by 0.223 points** [0.121, 0.327]. It accounted for 977 exclusive reference matches versus 685 for energy-free. Of the 127,904 decisions where both methods were strictly correct, the split was 973 versus 669. In all remaining decisions it was four versus sixteen. The exact advantage came from choosing among valid shortest routes. This distinction disappears on a Sudoku board with a certified unique solution.

## The next discriminating experiment

First finish the [locked FPRM transfer test](../family_transfer/PLAN.md). It asks whether the energy-free reader works on another solver's candidate distribution with the original weights. This study alone cannot answer that question.

The missing comparison is a **3 × 3 reader trained without energy**. On fresh Maze layouts, compare that model to the energy-free multiscale reader under equal total fitting time. Predeclare two patch starts per full start, a development-only selection rule and a tie break. Repeat the comparison over several independent groups of fits. Give both the same counts, duplicate convention, training labels and deployment candidates. Evaluate the locked choices on EBR and FPRM separately. Report overall strict success, misses on mixed panels, and variability across newly trained groups. Retain all candidates and confidence baselines.

If both readers reliably reach the same ceiling, put the next training budget into generating complementary attempts on panels where every candidate failed. On [Sudoku](../grid_reader/PLAN.md), where confidence already picked every available solution in the first reader study, the [site and branch controls](../branch_controls/PLAN.md) address the more consequential question of which interventions create a new solution.

## Reproduce the checks

The [main report](evidence/report.json) records all paired effects, timings and gates. The [training logs](../replication/evidence/jobs/9712073/train/9712073/train.jsonl) and [sealed choice receipts](../replication/evidence/jobs/9712073/score/9712073/locked.json) come from the Maze phases of job 9712073. The [additional checks](diagnostics.py) recompute the report before examining fit sensitivity, duplicate slots and reference ties. From the repository root run

```bash
python -m experiments.reader_challenge.diagnostics
```
