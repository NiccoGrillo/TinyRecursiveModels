# Which failures did a different checkpoint recover?

When all eight starts from one continued checkpoint failed, **replacing the last four with the released solver supplied a correct answer on 227 of 418 panels**. Using the other continued checkpoint supplied one on 129. Most of the difference came from cases where the first four starts had already produced four different wrong grids.

This is an exploratory breakdown of the [physical four-plus-four comparison](PLAN.md) on 8,192 generated mazes. The [earlier revision analysis](../revision_budget/DIVERSITY.md) motivated the groups. We use strict success throughout. The original decision rule and [registered report](evidence/report.json) are unchanged.

## Keep the first four starts fixed

A panel pairs a layout with its anchor checkpoint, either 17 or 53. In the **split** control, that same checkpoint ran twice at width four. We selected the 418 panels from 299 distinct layouts where none of its eight grids was correct. In **mixed**, the released solver replaced the second group. In **two**, the other continued checkpoint replaced it. Both used the same first four grids and matched draws for the new starts.

The first two result columns count panels containing a correct candidate. The last two count correct returns over four separately deployed readers per panel. Readers share the same candidates.

| Different grids among the first four | Mixed available | Two available | Mixed returned | Two returned |
| --- | ---: | ---: | ---: | ---: |
| 1 | 31 / 130 | 23 / 130 | 124 / 520 | 90 / 520 |
| 2 | 9 / 37 | 12 / 37 | 36 / 148 | 45 / 148 |
| 3 | 18 / 39 | 14 / 39 | 72 / 156 | 56 / 156 |
| 4 | 169 / 212 | 80 / 212 | 674 / 848 | 319 / 848 |
| All failures | 227 / 418 | 129 / 418 | 906 / 1,672 | 510 / 1,672 |

Mixed alone offered a solution on 140 panels, two alone on 42, both on 87 and neither on 149. Readers overlooked two available solutions across mixed deployments and six across two. The difference therefore came mainly from which candidates were generated.

Among the 1,672 reader decisions, mixed gained 561 and lost 165 against two. Four distinct first-half grids accounted for 355 of the 396 net gains. The small group with two distinct grids favored two. On panels outside this failure subset, mixed gained 150 decisions and lost 125. The two subsets together account for all 711 gains and 290 losses in the full-sample comparison.

## Can we tell whether all eight grids were identical?

The split records identify equal grids **within each half**. They cannot tell whether a grid in the first half equals one in the second. On 108 failed panels, each half separately repeated one answer four times. Those answers could be different.

The **joint** control ran all eight starts together and recorded equality across all eight. Independently selecting failures with eight identical joint grids yielded 108 panels from 79 layouts. Mixed supplied a solution on 23 and two on 17. All four readers selected a solution whenever one was available in this subset. The net six-panel gain came entirely from anchor 17, with 12 versus six. Anchor 53 tied at 11 each.

The two subsets happened to contain the same panel IDs. Packing changed 44 individual candidate grids across the full sample. The compact records give no complete list of those changes. Joint unanimity therefore cannot establish split unanimity.

## Limits and reproduction

Endpoint disagreement may reflect difficulty, uncertainty or proximity to a valid answer. The three split policies kept the first half fixed and never used this disagreement count to assign work. These conditional results cannot demonstrate a useful routing rule or communication between solvers. The sample and four reader deployments share fitted models. No subgroup significance test was registered.

The [CPU analysis](rescue.py) verifies the frozen report, prediction seals, scores and reader decisions before creating the [counts by anchor and reader](evidence/rescue.json). Reproduce with `python -m experiments.source_diversity.rescue --out experiments/source_diversity/evidence/rescue.json`.
