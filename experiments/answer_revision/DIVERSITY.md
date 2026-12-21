# Which wrong answers could the editor repair?

This **exploratory** analysis follows the [registered test](EVALUATION.md) on the same generated Maze layouts. In that test the paired editor lost to the independently trained private editor by 0.153 percentage points. The private worker can see only the puzzle and its own attempt at steps 18, 30 and 42. The other workers' outputs first enter its deployment when the reader ranks their complete drafts.

## Agreement among wrong answers

Both solvers saw the same 16,384 layouts. A panel is a layout under one solver. On 806 panels from 599 distinct layouts, none of the eight original answers passed strict scoring. Group these failures by how many different whole grids appeared among the first four starts, the ones eligible for editing. Each entry counts panels on which the reader returned a correct solution.

| Distinct grids among first four | Failed panels | Private | Paired | Paired with its own record twice | Four extra ordinary starts |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 219 | 3 | 2 | 2 | 12 |
| 2 | 69 | 6 | 4 | 5 | 8 |
| 3 | 63 | 19 | 18 | 18 | 10 |
| 4 | 455 | 261 | 215 | 221 | 100 |

When **all eight** starts returned one identical wrong grid, the private editor changed something on only 5 of 178 panels and the paired editor on 17. Neither recovered a solution. Four additional starts solved four. Conversely, when the first four grids were all distinct, the private editor proposed a change on every panel and solved 261 of 455.

Disagreement may mark errors a solver can already nearly fix. The private worker has no access to the disagreement count. Differences in puzzle difficulty, confidence or distance to a correct answer could explain the association. Identical endpoints can conceal different earlier histories.

## Does the peer explain a rescue?

Of 239 paired and 289 private rescues, 224 were shared. For the 15 unique to paired versus private, replaying the **same paired weights** with its own record in both slots still recovered 10. Of the five left, four survived replacing the peer's earlier readings with another worker's readings while retaining its endpoint. The remaining panel is a useful case to inspect. This sequence of retrospective filters cannot establish that the fifth case required a particular inference.

In both arms exactly 37 returned repairs matched the assigned peer at every changed position. That can happen even to a private worker that never sees this peer. The overlap counts measure agreement with endpoint symbols. They cannot establish copying.

Two examples use zero-based layout and slot indices. They are the first cases in solver and row order satisfying the stated conditions.

* **Seed 53, row 2455.** Only the paired arm had a correct candidate among the registered methods sharing the original eight starts. It returned slot 10, editing two cells of anchor 0. Neither changed token matched the assigned peer at that cell. Both tokens appeared among the first four endpoints at their respective positions. An indirect peer effect remains possible.
* **Seed 53, row 16060.** Only the private arm had a correct candidate and the first four endpoints were identical. All four private drafts made the same three changes and produced one distinct valid grid. Each new token was absent from those four endpoints at its position. Earlier probabilities could still have supported those tokens.

Only retained one-site drafts are archived, so discarded proposals are outside these comparisons. Separately, across the full sample, 1,106 of 1,111 strict successes displaced by the private one-site control still passed the supplied shortest-path test. Input preservation accounts for most of this control's strict losses.

The [diagnostic](diversity_diagnostic.py) checks the original report, training receipts, evaluation seals and duplicate-aware choices before computing [counts by solver and distinct layout](evidence/diversity_diagnostic.json). Reproduce with `python -m experiments.answer_revision.diversity_diagnostic --out experiments/answer_revision/evidence/diversity_diagnostic.json`. These subgroups and examples were chosen after inspecting outcomes. No new acceptance threshold or statistical claim follows.
