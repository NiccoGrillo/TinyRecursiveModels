# Does one round of proof by cases change what Sudoku search can solve?

PH4-S is a domain-specific algorithmic comparator. It receives the full givens, enumerates every candidate at the first minimum-domain blank, runs one bounded propagation sweep in each world, and lifts exclusions shared across all surviving incomplete worlds. A matched rival retains the same conditioned states and continues searching them. An ordinary depth-first solver spends the same sweep budget without initial speculation. See PROTOCOL.md for the frozen decisions.

| Sweeps per board | Serial exact | Cached cases exact | Joined cases exact |
|---:|---:|---:|---:|
| 16 | 46 | 45 | 44 |
| 64 (primary) | 96 | 96 | 96 |
| 256 | 152 | 151 | 151 |

There were 256 original boards from 6,936 eligible training-source originals. At 64 sweeps all three solved the same boards. Twenty-eight solved without a split. Of the 228 remaining boards, each arm solved 68. Even with two viable incomplete worlds, a strict shared reduction occurred on just 10 boards. The first parent sweep removed additional candidates on two, and the next MRV choice differed on two. The joint arm had zero exact gains over either rival. The empirical 95% paired bootstrap collapsed at zero because every primary paired outcome agreed. It supplies no population equivalence margin.

At the primary budget, serial, cached and joint used 12,396, 12,446 and 12,459 sweeps, respectively. Median batch-one solver times were 1.46, 1.46 and 1.45 ms on the recorded local arm64 CPU. Each solver ran in one Python thread. Deployment latency excludes split loading, outer scoring and serialization. A sweep ending early in contradiction can cost less than one full pass. The 16-sweep joint arm lost two exact solves to ordinary DFS and one to cached cases. At 256 sweeps the cached and joined arms lost the same one solve to serial DFS. The registered criterion for pursuing this policy failed.

The protocol uses row/column/box rules, fixed variable domains and a hand-designed search policy. A learned architecture cannot take credit for its deductions. Even a successful proof by cases here would certify a common consequence, not that each branch contributed a distinct complementary fact. The scope is one shallow split with these budgets and this ordering.

Run from repository root in a Python environment with NumPy and Python 3.10 or newer.

```sh
python -m unittest experiments.parallel_hypotheses_casesearch.test_study
python -m experiments.parallel_hypotheses_casesearch.study \
    --source "$SUDOKU_TRAIN_SOURCE" --cohort "$MATCHED_COHORT_JSON" \
    --out runs/parallel-hypotheses-casesearch
```

The source directory must contain the pinned original train.npz and its dataset.json. The default previous-membership file is the verified PH3 intervention ledger in this repository. The script verifies digests and reproduces PH3 membership before selecting fresh IDs. Result summaries, complete board-level outcomes, timing, environment and provenance are preserved in results/. Answer fingerprints permit exact reconstruction without redistributing puzzle grids. There are no learned weights.
