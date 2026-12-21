# What held up on new puzzles?

The [six comparisons](PLAN.md) all met the directional rule. The new Sudoku boards and natural Maze layouts estimate separate effects under specific generators. For official full-test scores use [the benchmark record](../official_eval/README.md). Nothing in this study demonstrates learned exchange between branches.

## Matched primary comparisons

Each entry gives the improvement of the first named method over the second, in percentage points. The limits are approximate two-sided 99.1667% bootstrap intervals, adjusted for six tests. Resampling keeps batches, both fits or all three draws together. Gains and losses count decisions. Puzzle counts are smaller when a puzzle receives several independent deployments. The uncertainty intervals are conditional on fixed weights and generator choices.

| Comparison | Baseline | Tested | Change [adjusted interval] | Gains / losses |
|---|---:|---:|---:|---:|
| Uncertain blank over serial confidence | 98.627% | 99.091% | +0.464 [0.299, 0.641] | 95 / 19 |
| Uncertain blank over random blank | 98.891% | 99.091% | +0.199 [0.075, 0.328] | 201 / 103 |
| Two-view forks over two ordinary views | 99.158% | 99.402% | +0.244 [0.146, 0.346] | 173 / 53 |
| Two-view forks over two-view random sites | 99.314% | 99.402% | +0.087 [0.008, 0.169] | 120 / 77 |
| Learned reader over most frequent grid | 97.054% | 98.568% | +1.514 [1.058, 2.018] | 94 / 1 |
| Learned reader over minimum energy | 96.696% | 98.568% | +1.872 [1.351, 2.458] | 115 / 0 |

All six effects were positive in each relevant repeat. See [Sudoku](evidence/fresh.json), [Maze](evidence/maze.json) and [influence diagnostics](evidence/influence.json). Analyses of sensitivity and additional controls beyond the registered claims are exploratory.

## Sudoku findings

At step 16,275 the same third-party TRM-MLP used 26 rounds per deployment on 16,384 new boards. Exact match requires the entire grid. Two views with targeted guesses keep six answers instead of the ordinary policy's 26. The longest dependency chain falls from 13 rounds to 11. Amortized time on a GH200 at batch 64 was 8.775 vs 8.902 ms per puzzle. Branches ran sequentially. There is no statistical speed claim.

Across 49,152 paired decisions the targeted policy generated an exact solution 127 additional times and selected it 120 additional times. On 274 of its 294 errors, none of its six candidates was correct. Selection was already close to the attainable accuracy. The incremental value of targeting an uncertain site is modest. Against random sites, only 152 distinct boards changed correctness at least once. After averaging three draws, 83 improved and 61 declined. Dropping the strongest draw puts the exploratory 95% lower bound at zero. The 23-clue group alone has a nominal interval extending below zero.

Even serial inference solved 98.627% on the selected stress set. These are difficult for a simple singles procedure and relatively easy for this TRM. On the [previously seen public sample](evidence/official.json) the gain of two-view forks over ordinary views was +0.758 points. The full public benchmark was already evaluated. The subset is a diagnostic on new random draws.

In the additional [digit controls](CONTENT.md), the second guess beat leaving that child unmodified by +0.124 points on [new boards](evidence/content_fresh.json) and +0.548 on the [public subset](evidence/content_official.json). Replacing it with rank 3 cost +0.041 points on new boards (nominal 95% interval −0.014 to +0.096 in favor of rank 2). The evidence favors trying another alternative. It does not consistently distinguish the best alternative rank.

## Maze findings

On 3,072 natural layouts, compare the same 24 answers per solver fit. Each of eight attempts has readings at 42, 84 and 168 EBR updates. The reader used 174.75 ms per puzzle at batch 16 and 1,344 total updates. All three selectors saw identical grids and energies. Voting counts identical answers. Energy takes the lowest score. The learned reader also has relevant auxiliary training. For strict shortest routes, the reader recovered 6,056 of 6,057 available successes among 6,144 decisions. On 87 of its 88 failures no candidate was valid. For reference-grid agreement it reached 93.522% against 92.725% by voting and 92.480% by energy. That objective leaves more selection errors.

On the induced 1,024 single-route layouts, strict and reference success coincide at 98.828% for the reader, 97.607% for voting and 97.900% for energy. This persistence argues against an explanation solely in terms of competing shortest routes. The altered layouts also have more walls.

Selective continuation used 651 mean updates and 101.34 ms. There were zero changed strict decisions relative to full depth. Reference-grid exact gained seven and lost nine. Equal observed strict outcomes do not establish population equivalence. Mixing four public starts with four continued starts was strongest on strict success at 98.926% in 47.95 ms, but its reference score fell 0.716 points relative to two continued solvers. This is a material scoring tradeoff.

## Implication

For strict success the clearest room for improvement is generating solutions missing from every candidate set. Validate the gains on independently trained weights before claiming they generalize across training runs. Preserve both Maze metrics, including the cost and provenance of extra training. For a communication claim, require an improvement over equally trained private proposals and trace it to information from another branch. No such claim follows from these results.

All [seven GH200 evaluations](evidence/jobs.json) finished. They consumed 15,985 GPU-seconds (4.440 hours) with no outstanding reservation. They used at most five slots concurrently and no individual job exceeded 1.78 hours. All predictions were rescored from the sealed private arrays.
