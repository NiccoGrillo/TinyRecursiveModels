# Which failures improved with longer training?

**The concentration of repairs on diverse wrong answers recurred.** When all four editable endpoints differed, longer training added 153 net correct returns across the two editor types. When all four agreed, it added zero. The [earlier diagnostic](../answer_revision/DIVERSITY.md) defined these groups after inspecting the first sample. This comparison uses the same definitions on a second sample. The groups were outside the [registered training-budget test](PLAN.md) and remain descriptive.

## Two separate samples

In each sample, a panel is one layout evaluated by one solver. Keep only panels where all eight original grids failed strict scoring. Group these panels by how many distinct whole grids appear among the first four starts, the ones the workers can edit. The private worker sees its own records twice. The paired worker sees its own records and a peer's. The reader chooses one answer from the original eight and four drafts.

The first sample contained **806 failed panels from 599 layouts**. The second contained **833 from 601 layouts**. Each sample began with 16,384 layouts evaluated under both solvers. Entries below count correct answers returned, with the denominator in the failed panels column. The final row is a subset of the first row.

| Distinct first four | Earlier failed panels | Earlier paired 8k | Earlier private 8k | New failed panels | New paired 8k → 16k | New private 8k → 16k | New width 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 219 | 2 | 3 | 219 | 1 → 1 | 1 → 1 | 8 |
| 2 | 69 | 4 | 6 | 80 | 5 → 7 | 4 → 8 | 8 |
| 3 | 63 | 18 | 19 | 62 | 11 → 16 | 11 → 14 | 14 |
| 4 | 455 | 215 | 261 | 472 | 216 → 311 | 254 → 312 | 100 |
| All eight identical | 178 | 0 | 0 | 191 | 1 → 1 | 1 → 1 | 6 |

## What changed on the second sample

Among the 472 panels with four distinct endpoints, paired revision gained 101 correct answers and lost six. Private revision gained 63 and lost five. Together these changes account for **153 of 167 net additional returns** on all failed panels. This counts the two editor types separately. A layout can contribute under both solvers and both editors.

Among the 191 panels with eight identical wrong answers, paired revision changed at least one draft on 40 panels at 8k and 61 at 16k. Private revision went from four to 63. All four deployments recovered exactly the same one panel. Four extra ordinary starts recovered that panel and five others.

At 16k, paired and private revision each returned 335 correct answers on the 833 failed panels. They shared 309 recoveries and each recovered 26 the other missed. Equal totals can conceal different failures.

## Limits

The private worker cannot observe how much the other starts disagree. Its similar pattern makes agreement a useful description of the errors. It cannot establish that exchanging information caused the improvement. Puzzle difficulty, proximity to a correct route and earlier probabilities could each affect both agreement and repair. Identical endpoints may conceal different trajectories.

The two samples use different layouts and draws but share trained models. Compare budgets within the second sample. The longer fit also changed the learning-rate schedule. The [counts and overlap records](evidence/diversity_diagnostic.json) include both solver seeds separately. The [CPU replay](diversity_diagnostic.py) verifies the original reports, seals, submitted decisions and scoring records. Reproduce with `python -m experiments.revision_budget.diversity_diagnostic --out experiments/revision_budget/evidence/diversity_diagnostic.json`.
