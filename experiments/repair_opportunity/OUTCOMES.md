# What the failed answers can supply

**Keep the eight independent attempts. Try a short revision after them.** Combining two of the first four answers could, with perfect hindsight, solve 120 cases missed by all eight. In 78 of those cases, a single symbol copied from one answer into another suffices. Yet on 885 of the 1,121 initial misses some part of a correct answer is absent from every one of the first four. A useful model needs the ability to propose a symbol even when all its witnesses agree.

These are retrospective bounds on **available answers**. No revision model was run. The [archive](../history_control/OUTCOMES.md) was already scored and helped motivate the question. The [receipt from job 9716956](../family_transfer/evidence/jobs/9716956/opportunity/summary.json) and [derived distances](../family_transfer/evidence/jobs/9716956/opportunity/opportunities.npz) are the only new evidence. No protected grid is reproduced here.

## What is one case?

Each of two frozen energy-based solvers made eight independent starts through step 42 on the same 16,384 Maze layouts. The unit below is one solver on one layout. On 1,121 of 32,768 such panels, the first four answers all failed. Those failures cover 816 distinct layouts. Of these panels 787 still had no solution after all eight starts, covering 585 layouts. An answer must preserve the input and contain a shortest route. Every layout here admits multiple such routes.

For any chosen donors, minimize the number of positions where a valid whole answer needs a token that **none of the donors predicted at that position**. The [dynamic program](README.md#exact-computation) searches over every shortest route offline. The single-donor distance counts edits from one grid. A multi-donor distance allows free switching between donors, so a distance of one can still entail changing many squares in any one draft. A zero distance means that copying alone could suffice.

## Fresh attempts and copying cover different errors

| Among the 1,121 initial failures | Some pair could supply a valid answer | No pair could | Total |
|---|---:|---:|---:|
| At least one of attempts 5–8 succeeded | 98 | 236 | 334 |
| All four fresh attempts failed | **120** | 667 | 787 |
| Total | 218 | 903 | 1,121 |

Grant a perfect method the best of six pairs and an independent choice of donor at every square. It can cover 218 cases. Allowing all four sources together adds only 18. Even this more permissive ceiling is 98 cases behind the actual four fresh starts, a difference of −0.299 percentage points over all deployments, with a descriptive 95% layout interval of [−0.415, −0.183].

A weaker check asks whether the union of two grids contains every mark on a valid route. It gives **374** cases. In **156** of them copying cannot remove an unwanted mark or fix another unsupported token. At the opposite extreme, testing only the recorded reference would count just 99 of the 218 opportunities.

### Even replacing one ordinary start is risky

Keep a uniformly chosen subset of the four fresh starts. Fill the remaining slots with successive edges of a separately randomized cycle through the first four donors. Give each edge a perfect answer whenever its two donors support any valid answer. For each archived panel let F be the fraction of surviving subsets with a correct fresh answer and R the fraction of cycle orders with a feasible assigned edge. Its expected coverage is F + (1 − F)R. Only the two random assignments need be independent. No independence of solver outcomes is assumed.

| Fresh kept | Correct from those starts | Further cases a perfect copier could add | Total ceiling | Fit 17 | Fit 53 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.00 | 190.33 | 190.33 | 97.67 | 92.67 |
| 1 | 120.25 | 136.40 | 256.65 | 131.60 | 125.04 |
| 2 | 210.50 | 85.47 | 295.97 | 153.90 | 142.07 |
| 3 | 279.75 | 43.83 | 323.58 | 170.75 | 152.83 |
| 4 | 334.00 | 0.00 | **334.00** | **181.00** | **153.00** |

The arithmetic averages every subset and all 24 cycle orders. These bounds apply to the stated assignment. As a sensitivity check, keep three fresh attempts and pick a pair with maximum Hamming disagreement, breaking ties uniformly. The ceiling rises to 342.54. That is only +0.026 points [−0.021, +0.075], losing on fit 17 and gaining on fit 53. Realizing it still requires a perfect copier. A learned method with unrestricted new tokens could exceed these bounds. This comparison fixes slots and ignores any speed advantage of copying, which needs a separate end-to-end timing study.

## How much work remains in the 120 cases?

These 120 panels cover 113 layouts, with 60 panels per solver. Four distinct first answers appear in 116. Only 49 have exactly one feasible pair. Only three are solved by any of four plurality drafts with different tie breaks. A random assignment of four cycle edges covers 103 on average with perfect copying. Random independent per-square copying on those edges would cover only 7.50 on average.

| Maximum edits to one draft | A compatible pair can supply the changes | Some first-four grid is within this many arbitrary edits | Lowest-energy first-four grid is that close | Some first-eight grid is that close |
|---:|---:|---:|---:|---:|
| 1 | 78 | 81 | 35 | 96 |
| 2 | 102 | 105 | 53 | 117 |
| 4 | 114 | 117 | 87 | 118 |
| 8 | 118 | 119 | 112 | 119 |

Each column gives a separate hindsight minimum. The first takes the best pair in either direction. A fixed directed four-edge cycle reduces the expected one-edit opportunity to 50.5 cases. Selecting a good starting draft matters. The 81 nearby single-parent corrections also make an independently trained private model a serious rival. Across **all 787** width failures, an arbitrary one-symbol change to some first-four grid could solve 128 cases. Restricting that change to a token seen in one of the other first-four grids caps it at 78.

**Example from fit 17, row 8685** (zero-based, chosen after inspection). The first four grids were 1, 6, 6 and 8 changes away from their respective nearest correct answers. The next four were 5, 5, 5 and 7 away. Only the first pair supports a valid crossover. The two grids disagree in seven positions. Exactly one of the 128 possible crossovers succeeds. It takes one symbol from the second grid and keeps the remaining six disagreements as the first grid proposed. The recorded reference needs 22 tokens supplied by neither of those grids. A unique reference target could teach much larger changes than needed.

If a model appended every possible two-parent rescue while preserving the original eight, these 120 opportunities would raise availability by at most **0.366 points** [0.299, 0.436]. That ceiling grants all pairs, unlimited oracle choice and perfect coordination. Returning a correct grid also requires selecting it. An added bad proposal can still displace a correct original.

## The 885 panels requiring an unsupported symbol

The median minimum count is six. The middle half ranges from one to 36 and the maximum is 104. Four new starts solved 232 of these cases. Within the 653 still unsolved the median rises to 13, with quartiles two and 42.

| Minimum unsupported positions with all four | Panels | Fit 17 | Fit 53 | Fresh solved | Still unsolved | Same cost as best single |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 237 | 125 | 112 | 87 | 150 | 91 |
| 2 | 103 | 58 | 45 | 33 | 70 | 32 |
| 3–4 | 77 | 47 | 30 | 26 | 51 | 16 |
| 5–8 | 46 | 32 | 14 | 15 | 31 | 10 |
| 9–16 | 59 | 35 | 24 | 16 | 43 | 26 |
| 17–32 | 113 | 53 | 60 | 26 | 87 | 76 |
| 33–104 | 250 | 116 | 134 | 29 | 221 | 211 |
| Total | **885** | **466** | **419** | **232** | **653** | **462** |

**Sharing and proposing new symbols may help on the same cases.** Combining four donors lowers the required number of unsupported positions relative to the closest single grid on 423 panels. Some pair already lowers it on 421. Of 417 panels needing one to four unsupported symbols, 373 have four distinct answers and 271 remain unsolved by fresh starts. In 103 of those unresolved cases, combining four answers reduces the missing count to one while every original among those four is at least two edits away. On fit 17, row 268, the best original requires eight edits, the best pair lacks two symbols, and the full set lacks one.

**Agreement can conceal a much larger failure.** On 237 panels the first four answers were identical and wrong. Every one required at least ten changes. Their median was 44, and 174 needed more than 32. Four fresh attempts solved 36 of the 237. These conditionals do not estimate the failure rate among all agreeing panels. They explain why a disagreement-only mechanism needs an independent source of exploration.

The practical next step is [a learned revision alongside ordinary width](DESIGN.md), with one-site and single-parent alternatives that could explain an apparent win. Information in the probability histories can go beyond these decoded-grid bounds. The diagnostic provides no estimate of learned performance.

## Reproduce the analysis

From the repository root run the following. The check verifies the frozen diagnostic, its result hashes, all original solver and layout indices and all eight archived strict flags on included panels. It recomputes the original summary and the new distributions, overlaps, allocation averages and examples. No separate test data, pretrained weights or private grid arrays are needed.

```bash
python -m experiments.repair_opportunity.analyze
python -m pytest -q experiments/repair_opportunity
```

The [calculation](analyze.py) resamples 16,384 whole layouts 20,000 times with seed 27611, preserving both solver observations. Cases already solved by the first four have zero change in availability. Intervals describe layout variation conditional on these fits. These exploratory choices were made after seeing the archive. They are unsuitable for confirmatory inference.

To reproduce the directed one-site bound, work in the same directory as the commands above. For each directed edge, select the borrowed-symbol count relative to its starting parent. Test all four edges together before averaging over assignments.

```python
from itertools import permutations
import numpy as np
from experiments.repair_opportunity.analyze import load
from experiments.repair_opportunity.opportunity import PAIRS

d = load()
counts = []
for p in permutations(range(4)):
    arcs = list(zip(p, p[1:] + p[:1]))
    j = [PAIRS.index(tuple(sorted(e))) for e in arcs]
    r = [int(a > b) for a, b in arcs]
    possible = (d["pair"][:, j] == 0) & (d["borrowed"][:, r, j] == 1)
    counts.append((possible.any(1) & ~d["fresh"]).sum())
print(np.mean(counts))
```
