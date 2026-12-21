# Robustness study • 21 December 2026

Frozen before the first GPU evaluation. The plan, inputs and program hashes travel with the jobs. The upstream revision is f6c35165. No fine-tuning, policy search, early stopping, oracle route selection or use of the protected 896 Sudoku holdouts. One GH200 per evaluation, four hours maximum, up to five jobs including pending jobs. Retry infrastructure failures on the same inputs. Any substantive change after launch requires a dated amendment.

## Claims and decisions

The target is improved answer selection or generation under fixed recurrent work. A win does not establish communication between branches. The following **six directional comparisons** form one family. Report two-sided 99.1667% percentile intervals (0.05 / 6 across both tasks), preserving the full set of comparisons even if some fail. Positive support requires a lower limit above zero and positive point estimates in each stochastic draw or fit where applicable. A negative upper limit indicates a reversal. Otherwise leave the claim unresolved. Always show the point differences in both Sudoku strata. If their signs disagree, restrict interpretation to the equal mixture.

1. Fresh Sudoku, uncertain forks minus serial confidence archive. Is trying digits better than keeping the best ordinary reading?
2. Fresh Sudoku, uncertain forks minus random-site forks. Does location matter for one view?
3. Fresh Sudoku, two-view forks minus two ordinary views. Does the complete policy improve on ordinary symmetry augmentation?
4. Fresh Sudoku, two-view forks minus two-view random-site forks. Does location matter after matching views, clock and ranking?
5. Fresh natural Maze, learned reader minus most frequent intact answer. Is strict route selection better than voting on the same bank?
6. Fresh natural Maze, learned reader minus minimum energy over all readings. Does it beat the model's own ranking signal on those same candidates?

Use 50,000 bootstrap draws. Keep stochastic repeats within puzzle, average their binary outcomes, then resample whole batches with replacement to preserve any dependence on common draws or allocation. Stratify fresh Sudoku by clue count and retain equal weights. Use identical sampled units for the two sides. Show nominal 95% descriptive intervals elsewhere. Intervals describe input variation conditional on the fixed weights, seeds, generators and stress selection. Rare discordances limit precision. Do not equate failure to detect differences with equivalence. Timings are synchronized amortized device-run wall time, conditional on batch size, with no speed hypothesis.

## Sudoku

Use frozen BF16 gaoxin492 TRM-MLP step 16,275. Generate 32,768 new puzzles each with 24 and 23 clues using the replication generator with base seed 0x5ca7a91b35000000. Independently certify unique answers. Per stratum take 8,192 with most blanks remaining after naked and hidden singles, then most enumerator nodes and ascending puzzle hash. Order by SHA-256 with prefix robust-order/. Audit earlier IDs, available digit-canonical puzzle and solution forms, previous generated split and all official rows. Halt on overlap. This tests a selected stress distribution. Unknown upstream training membership and unchecked geometric equivalents limit independence.

Report an additional diagnostic on 32,768 **previously evaluated** public Sudoku-Extreme boards. Stable-sort by rating, split into four equal ranks (ties can cross strata), sample 8,192 from each without replacement and shuffle with NumPy default_rng(2160931). Keep retrospective results for whole rating bands separate. No official leaderboard replacement. Report every method including unfavorable results.

One deployment spends 26 recurrent rounds, 21 shared two-layer module calls per round. Score the final intact grid on all 81 digits. Rank by mean maximum StableMax confidence over original blanks. No label, solver or projection participates in inference. The serial terminal uses round 26 and the archive can choose from 1–26. The single-view policy saves parent readings at 6, 10 and 14. Two private children each try one top-two digit in the original blank with smallest probability margin for one round, then release it for one round. The random control chooses a uniform blank and the no-edit control actually executes both unchanged children. Two ordinary views each run 13 rounds and expose all readings. Two-view forks use two parents at 9 and four released children at 11. Transform the second view back before selection. Matched draws share the same transform. For global batch b and draw r use 19000121 + 100 b + 10 r, offset 7 for the transform, 0 for random site in one view and 1, 2 in two. Average three single-run outcomes, never choose the best of three. Report availability of a correct answer separately from selected accuracy.

## Maze

Use the registered generator and 3,072 new natural Maze-Hard layouts plus induced single-shortest-route variants of the first 1,024. Exclude prior wall masks including rotations and reflections. A variant closes cells on competing routes and can change topology and wall density. Keep paired layouts linked when analyzing shifts. The stress stratum is a sensitivity check, not an isolated intervention on route ambiguity.

Use existing continued EBR checkpoints and private readers at fits 17 and 53, with eight starts and readings at 42, 84 and 168. Apply all three selectors to the exact same 24 answers per fit. The primary metric requires a shortest route with every off-route cell preserved. Record reference-grid exact match separately. Also describe selective depth vs full and mixed vs continued sources. No noninferiority or compute saving claim from an inconclusive accuracy difference. Relate differences to actual time and total work. No new training seeds are implied.

## Integrity

Check source and weight hashes, order and coverage, native model parity where applicable, paired counts, work, candidate membership, scores and run completion before publication. Keep private boards and predictions outside Git. Store aggregate receipts and traceable job IDs only. Present prior official scores as benchmark context, resampled public results as diagnostics, and new generated results as stress tests. No metric, model family or split may silently substitute for another.
