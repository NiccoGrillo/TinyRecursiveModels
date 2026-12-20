# Branching helped on Sudoku. Simple confidence was sufficient.

The [planned comparison](PLAN.md) was the trained grid reader against a learned confidence control on the same nine complete boards. **Both selected the correct answer whenever one was available, in both fits.** Mean confidence alone did the same. Learning a spatial score has no demonstrated benefit here. We would keep mean confidence.

The separate comparison with a longer serial TRM was positive. The branch policy improved exact accuracy by **1.218 percentage points**, with a paired 95% interval of **[1.007, 1.425]**, at 26 solver updates each. Use this as evidence about how to spend a fixed amount of solver work. Training a richer selector did not account for that improvement.

## Results on 32,768 held-out training-file puzzles

| Procedure | Whole grids solved | Accuracy | Updates | Measured ms per puzzle |
|---|---:|---:|---:|---:|
| Native frozen TRM, 16 steps | 28,446 | 86.81% | 16 | 5.25 |
| Same model, 26 serial steps | 29,127 | 88.89% | 26 | 8.53 |
| Branches with one board reader | 29,526 | 90.11% | 26 | 8.55 |
| Same candidates with fitted confidence | 29,526 | 90.11% | 26 | — |
| Same candidates with mean, minimum or halt | 29,526 each | 90.11% | 26 | — |
| Most frequent intact board, then confidence | 29,525 | 90.10% | 26 | — |
| At least one correct grid among nine | 29,526 | 90.11% | 26 | Oracle |

Job 9703656 used a single GH200 for 916 seconds including candidate collection, training and evaluation. Timings are device-resident means per board across twelve synchronized calls on the same batch of 64 development puzzles. The branch timing includes the seed 17 board reader and sequential execution of the two branches. We did not separately time the simpler selectors. Neither policy has a demonstrated speed advantage at equal total work.

Each branch receives one temporary digit for one step and the original puzzle for one step. The parent runs to 14. Two branches at each of steps 6, 10 and 14 add 12 updates. There are nine unprojected predictions, three parent grids and six from the branches. Compared with 26 serial steps, the search gained 798 puzzles and lost 399. Against the 16-step reference it gained 1,131 and lost 51, a larger contrast at unequal work. The intervals condition on this frozen checkpoint and resample puzzles, keeping all results for a puzzle together. Identical outcomes across seeds do not double the sample size.

## Could the tie be a measurement error?

There were 6,549 panels with distinct predictions and 3,315 containing both a correct and an incorrect grid. The two grid readers chose a different candidate index from mean confidence on 1,711 and 1,817 puzzles. Halt disagreed on 25,945 indices. Index differences include repeated copies of one board. The actual success flags did not differ. The reader inputs contain no correctness bits. The job froze all four models and recorded candidate grids and indices before opening the test targets. The [report](report.py) rechecks each selected success against the candidate flags. The result is a tie on this sample, with no discordant pairs from which to estimate a nondegenerate interval.

I independently [regraded](regrade.py) all 294,912 raw candidates against the certified targets and recovered every result. The seed 17 board reader and mean confidence chose different incorrect grids on 1,298 of the 3,242 puzzles with no correct candidate. See the [regrade receipt](evidence/regrade.json). The [upstream TRM objective](../../models/losses.py#L70-L88) already supervises the halt head with whole-sequence correctness. A halt-based selector therefore has relevant prior training.

**Which guesses made a difference?** Of the 798 puzzles newly solved over 26 serial steps, 348 were available only from a top-digit branch, 363 only from a second-digit branch and 87 from both. In 641 of those 798 puzzles, only one of the nine predictions was correct. These are exploratory counts. Observing complementary solutions from independent branches does not imply the branches communicated.

**Exploratory breakdown.** The first two times together supplied 708 solutions missing from the last set of three. Conversely the last set supplied 611 missing from the first six. Of the 3,242 failures, 3,234 already contained more than one distinct prediction. Producing different answers therefore leaves the main problem open. A stronger generator has to produce a correct one. Counts describe availability in the recorded panels, without rerunning a cheaper policy.

The [membership audit](cohort.json) excludes earlier project puzzles as described in the [protocol](PLAN.md). This is an internal split of Sudoku-Extreme's training file. We do not know the released TRM checkpoint's exposure to this file. The result does not establish performance on the official test or transfer of the Maze weights. It also does not test communication between branches. Earlier adaptive Sudoku policies shared work across inputs, so their absolute accuracies are not comparable to this fixed per-puzzle budget.

[Job receipt](evidence/jobs/9703656/done.json) · [Frozen choices of models](evidence/jobs/9703656/frozen.json) · [Recomputed contrasts](evidence/report.json) · [Accounting](evidence/allocation.psv)

Reproduce from the repository root using the stored outcome flags.

```bash
python -m experiments.grid_reader.report experiments/grid_reader/evidence/jobs/9703656 --out /tmp/grid-report.json
cmp /tmp/grid-report.json experiments/grid_reader/evidence/report.json
```
