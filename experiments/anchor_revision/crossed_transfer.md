# Can one conditional Sudoku literal identify transfer?

An ordinary two-solution lookup selected the full target on all 42 matched recipients. Each original pivot assumption and each selected off-pivot digit independently identified the same completion. A positive neural result on those supplied clues could therefore be explained by selecting a completion. We stopped at the identifiability audit.

## Opportunity

All 256 certified training parents served as potential donors. The 158 discovery and 128 fresh parents served as separate recipients. Each positive required identical pivot cell, assumed digit, off-pivot cell and conditional digit, with the off-pivot digit changing across both worlds in both parents. Both recipient completions differed from both donor templates. Every pair had a different source-file family and at least one differing clue-count invariant under Sudoku geometry and digit permutations. The invariant filter can discard unrelated pairs. Coverage refers to this filtered set.

| Unique recipients satisfying criterion | Discovery | Fresh |
|---|---:|---:|
| At least one positive | 24/158 | 18/128 |
| Positive outside pivot row, column and box | 13 | 13 |
| Both recipient worlds covered, allowing different donors | 3 | 4 |
| Same donor reproduces both pivot-to-literal mappings | 2 | 0 |
| Same assumption, wrong conditional digit from another donor available | 3 | 2 |
| Same assumption, invariant digit from another donor available | 5 | 6 |
| Remote positive with both controls at that location | 0 | 0 |

There were 37 and 29 matching tuples, using 25 and 19 distinct donors respectively. A sensitivity check fixed the 120 training donors from the largest family and excluded that family from all recipients. Coverage fell to 9/77 and 8/64, with zero same-donor two-world mappings in either cohort.

## Read-only control

For one tuple per covered parent, selected by world, cell and donor ID, an independent solver enumerated completions directly from untouched recipient givens. Filtering that bank by the pivot alone or by the matched literal alone recovered the full target in every case. Direct solving with each single clue gave identical results. Combining the correct pivot with the stale literal from the donor's other world yielded zero solutions in all 42. Thus a stale intervention also creates an inconsistent input when the correct pivot is supplied. Every recipient had solution differences beyond the pivot and transferred site.

Only two discovery witnesses and one fresh witness admitted a second qualifying context at the deterministic witness location. Choosing the first such donor by identifier without inspecting its conditional digit produced zero matches in the three cases. This tiny conditional denominator gives no estimate of transfer accuracy. Positive witnesses themselves were selected using certified solutions on both sides. These are offline opportunity counts.

The script checks all three private archive digests against repository manifests and verifies the immutable source CSV before attributing families. The JSON records per-parent witnesses and aggregate counts without grids. From the repository root, reproduce with `PYTHONPATH=. python3 -m experiments.anchor_revision.crossed_transfer --work .. --source /path/to/original/train.csv --out experiments/anchor_revision/crossed_transfer_result.json`.
