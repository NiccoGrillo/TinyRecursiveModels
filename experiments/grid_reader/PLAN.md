# Can we choose well on Sudoku too?

**Decision before training.** On 32,768 held-out Sudoku-Extreme puzzles, compare exact whole-board success of an independently fitted grid reader and a scalar calibration network on identical candidates. Average paired differences over two matched fit seeds, resample entire puzzles 20,000 times (seed 27611) for a two-sided percentile 95% interval and require a positive lower bound and both fit differences positive. Compare to the confidence and halt heuristics too. A practical advantage over serial reasoning requires a separate win against TRM at equal work. A win at fixed coverage does not demonstrate improved generation.

## Generator

Freeze the released Sudoku TRM at step 16,275. Keep its three raw predictions at steps 6, 10 and 14. At each step take the blank with the smallest top-two digit probability margin under StableMax. From the same parent state run two two-step continuations, each inserting a different one of those two digits for exactly one step. Restore the original input and run the second step before reading the result. No state is written back. Keep all nine uncorrected grids including any that violate clues. The generator uses blank and symbol encodings. No row, column or box checks enter it or the reader.

This costs 26 macro updates and has serial dependency depth 16. The timed implementation executes the child calls sequentially at batch 64. Also run the same parent to the native evaluation horizon and 26 updates without any forks. Timing uses 12 synchronized blocks after 4 warmups on development. The serial suffix costs extra for evaluation only.

## Selection and training

Report raw halt logit, minimum and mean confidence over original blanks, most frequent intact answer (mean confidence to break ties), and the last parent. The neural scalar control sees all three confidence features and parent time. The board reader sees the original puzzle, its own candidate, time, counts and mean confidence. Use the same [reader architecture and objective](../answer_archive/reader.py) as on Maze with 11 tokens and a 9 by 9 grid. Replace energy by 600 + 400 times mean uncertainty. Retain the highest mean confidence representative of each distinct grid. Both trained controls get the same correctness bits, draws, digit permutations, AdamW schedule, 4,800 updates at batch 64, 200 warmup steps to 0.0008, cosine decay to 10% and 0.99 EMA. Half the draws come from panels with both a correct and incorrect candidate. Report final weights only, seeds 17 and 53. Record full predictions before opening test targets.

## Scope

Use the first 32,768 records of the earlier [training archive](../consequence_reader/cohort.json) for training and the next 4,096 for development. The [fresh IDs](cohort.json) come from the next 16 MiB after the original 224 MiB prefix of the same pinned training CSV. Exclude prior IDs, the protected cohort and digit-renamed equivalents of previous boards and solutions scanned by [inputs.py](inputs.py). An independent enumerator verifies uniqueness. The released checkpoint's training exposure to this file is unknown. This is a new reader split, separate from the official test benchmark. Refit the decision rule on Sudoku. This tests transfer of an approach and gives no evidence about reusing Maze weights on Sudoku.
