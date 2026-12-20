# A learned reader beat full-depth energy ranking at a quarter of the solver work

**20 December 2026.** On 16,384 fresh generated 30 × 30 mazes, the individual reader at 42 steps solved **97.586%** versus **96.786%** for energy ranking through 168. It used the same eight starts. The gain was +0.800 percentage points [0.661, 0.943]. The two systems took **43.8 and 174.3 ms per maze**, respectively. All eight pairings improved. The [primary efficiency test](PLAN.md) passed. The [test for using other attempts' histories](#did-linking-the-attempts-help) failed.

![Errors per thousand decisions, split by absent solutions and mistakes in selection](evidence/errors.svg)

## What changed

One 3,200-step individual reader was near ceiling on development while the second was still struggling. Before examining the [first study's test results](../answer_archive/OUTCOMES.md), we fixed a comparison of five 44,260-parameter readers trained from scratch for 9,600 updates with the same 16,384 training panels and a longer learning-rate schedule. The training signal includes additional correctness bits for complete answers. The input maze, proposed grid, clock, generic symbol counts and energy suffice for the individual reader. Every score is computed separately. Duplicate handling and the final choice compare candidates. No path checker runs in the model. The two ordinary EBR solver checkpoints are fixed throughout.

The [new split](evidence/fresh.json) excludes 168,984 previous wall patterns under rotations and reflections. Each of the 16,384 layouts was evaluated with two ordinary solvers and four reader seeds, giving eight separate pairings. Each deployment uses a single reader. Energy choices repeat across the four reader seeds. Pair outcomes within a layout, average across pairings, then resample whole layouts 20,000 times for percentile 95% intervals. The intervals condition on the trained fits. They do not measure variation over new training runs. Exact compares with one reference. Every maze here has multiple shortest paths. Strict requires a shortest route and preservation of the input. The supplied shortest-path metric agreed with strict.

## The primary comparison

| Eight ordinary attempts | Depth | Descents | Answers | Strict | Exact | ms per maze |
|---|---:|---:|---:|---:|---:|---:|
| Energy at 42 | 42 | 336 | 8 | 96.149% | 92.795% | — |
| Individual at 42 | 42 | 336 | 8 | **97.586%** | **93.771%** | **43.8** |
| Energy on last eight | 168 | 1,344 | 8 | 96.567% | 93.219% | 173.5 |
| Energy across all three readings | 168 | 1,344 | 24 | 96.786% | 93.289% | 174.3 |
| Individual across all three readings | 168 | 1,344 | 24 | **98.471%** | **94.304%** | — |

The fresh timing run measured three policies. Short scoring receives only the first eight answers, and duplicate removal is confined to that set. On development, standalone generation through 42 reproduced the longer prefix bitwise. The full individual score and duplicate mask reproduced the original reader. Predictions and their digests were saved before loading answers. The [scoring program](longscore.py) times actual short and long executions separately from the common-prefix comparison.

| Solver seed | Reader seed | Strict rescues vs archive | Strict harms | Net points |
|---:|---:|---:|---:|---:|
| 17 | 17 | 203 | 63 | +0.854 |
| 17 | 53 | 202 | 65 | +0.836 |
| 17 | 79 | 202 | 63 | +0.848 |
| 17 | 107 | 198 | 65 | +0.812 |
| 53 | 17 | 177 | 51 | +0.769 |
| 53 | 53 | 176 | 51 | +0.763 |
| 53 | 79 | 177 | 51 | +0.769 |
| 53 | 107 | 174 | 52 | +0.745 |

These are **1,509 gains and 461 losses across 131,072 paired decisions on 16,384 mazes**. The average net is 131 more solves per 16,384 mazes, about 25% fewer mistakes. The exact comparison gained 1,334 and lost 703, +0.481 points [0.343, 0.622]. Against energy on the same first eight, the short reader gained 1,886 and lost two strict outcomes, +1.437 points [1.303, 1.576].

Full-depth individual versus archive energy gained 2,211 and lost three, **+1.685 points [1.527, 1.846]**. Reference exact gained 1.015 points [0.888, 1.144]. With this same reader, continuing to 168 instead of stopping at 42 added 0.885 strict points [0.778, 0.993]. Extra solver work still helps. A fourfold saving applies to the comparison with full-depth energy ranking. The short reader gives up accuracy if the alternative is the same learned reader run at full depth.

## Did linking the attempts help?

| Full-depth reader | Strict | Exact | Mean pair ordering error |
|---|---:|---:|---:|
| Individual | 98.471% | 94.304% | 0.032% |
| Votes at each time | 98.475% | 94.664% | 0.055% |
| Own history | 98.476% | 94.285% | 0.023% |
| Own history and votes | 98.431% | 94.582% | 0.287% |
| Linked histories | 98.472% | 94.630% | 0.049% |

The error column compares every distinct correct grid to every distinct incorrect one within each mixed panel, with half credit for ties and equal weight for each panel. There were 2,243 and 1,977 mixed panels by solver. The metric can improve without changing a winner.

The linked reader gained 65 and lost 11 against own history with anonymous votes, +0.041 points [0.027, 0.056]. Reader seed 17 had a **negative** mean effect and seed 107 supplied 47 of 54 net gains. The comparison failed the prespecified criterion. Against individual scoring the linked reader gained 17 and lost 16, +0.0008 points [−0.0076, 0.0092]. Against anonymous votes it gained 15 and lost 19. Against own history alone it gained eight and lost 14. Votes were slightly ahead of links on reference exact as well.

**Why exact looks different.** Links beat the individual reader by 0.326 points on reference exact [0.232, 0.419]. The [post-test comparison](evidence/headroom.json) found 770 versus 341 exclusive matches on decisions where both methods were strictly correct. On decisions where only one method was strictly correct the split was 14 versus 16. The exact advantage came from choosing among valid routes. It cannot substantiate a gain in solving.

An individual reader may learn to recognize local defects and prefer shorter plausible outputs using counts. The earlier [failure audit and link interventions](../answer_archive/OUTCOMES.md) support this simpler account. Very little room remains for any ranking change. The results cannot exclude a benefit on a different set of alternatives. Comparing the two studies directly also changes the test split, number of seeds and learning-rate schedule. We cannot assign the entire change across studies to training duration.

## Why generate different answers next?

The [additional diagnostic](evidence/headroom.json) separates the **32,768 solver-layout sets** from the **131,072 reader decisions**. Of the 787 sets with no shortest route at 42, another 209 first had one at 84, and 82 at 168. The remaining 496 lacked a solution at every reading. The upper bound for selection rose from 97.598% to 98.486%. With four reader seeds per solver, the individual reader missed only 16 of 14,588 early decisions that contained both correct and wrong options (0.110%). It missed 20 of 16,880 such full-depth decisions (0.118%). Of its 2,004 full-depth errors, **1,984 (99.0%) lacked a correct option**. Out of 1,169 short-to-full rescues, 1,160 required a solution that was absent at 42. Nine already had a correct alternative and nine other decisions were spoiled.

Could an allocator just decide when to restart? Keep four guesses at 42, then spend another four blocks of 42 on continuing them or starting fresh. The first four all failed in 1,121 sets. In 116 sets only continuing produced a shortest route. In 165 only fresh starts did. Both options could succeed in 169. Neither succeeded in 671.

| Number continued out of four | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| A solution was available | 97.598% | 97.592% | 97.565% | 97.518% | 97.449% |

We averaged all fixed subsets at each allocation to remove dependence on a convenient order. Even choosing with hindsight over these realized options could cover only 97.952% of sets. That leaves **0.354 points** above always restarting in availability. A real allocator cannot see the endings. These are exploratory upper bounds for this bank and budget. They do not bound models that generate new candidates. We will use the fixed mixtures as controls for [a proposal to condition new attempts on earlier mistakes](NEXT.md).

## Costs and limits

Standalone timing used one GH200 and batches of 16 development mazes, 12 synchronized measurements per policy on each of four partitions, with order rotated. This includes initialization, solver, requested decodes, energy, selection and returned grid. Short versus archive took 43.80 versus 174.33 ms per maze on solver 17 and 43.75 versus 174.24 on solver 53. Both speed ratios were 3.98. Peak additional allocations were about 2,709 MiB for short, 2,822 MiB for archive and 2,822 MiB for terminal. This is amortized batch time on these kernels. Single-maze latency and scaling on other machines are open.

[Training](evidence/allocation.psv) took 2,174 GPU-seconds for all 20 fits on a previously collected bank. [Scoring](evidence/scoring.psv) took 6,391 GPU-seconds including the 19-second failed startup before any prediction. The [repair](README.md#reproduce) enabled gradients for the kernel self-check only. Total for this study was 2.38 GPU-hours in addition to the earlier reader study's 1.10 GPU-hours including collection. Underlying solver pretraining is excluded. No new coefficients or checkpoints were chosen on test outcomes.

This is evidence about the trained system with extra supervision on new layouts from the same generator. It is separate from results on official Maze-Hard, a comparison with other published architectures or evidence of Sudoku transfer. [All paired results](evidence/report.json) · [Code and procedure](README.md) · [Training receipts](evidence/training.json) · [Layout audit](evidence/fresh.json).
