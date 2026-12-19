# Can a second trial learn from the first two guesses?

[Six-page explanation](../../docs/parallel_hypotheses/notebook.pdf) · [Decision before fitting](DESIGN.md) · [Execution plan](TEST.md) · [Review](REVIEW.md) · [Reproduction](REPRODUCE.md)

**19 December 2026.** The new network learned from the first attempts. It produced 99 more immediate exact grids on average than an equally trained network that knew the guesses alone. **The main test failed.** The extra solutions were mostly ones the other search recovered later. Final whole-grid accuracy was 95.667% versus 95.668%. The data do not establish that the reader needed two responses, their specific pairing or early interaction. A simpler conditional schedule gained 32 solves over the prior frozen policy in a secondary comparison.

## What the two networks actually do

The [earlier result](../recurrent_repair/README.md) was that a learned proposal increased full-grid accuracy on a separate cohort. Both trials were chosen solely from the original solver's clues and predictions. The first pair could affect the final answer and whether to continue, but the second proposal never saw their predictions. This study changes only the second proposal in the trained comparison.

1. **Make two attempts.** Use the public full-size MLP TRM at step 16275 and the previous 19,394-parameter network (parent-17). With all clues visible, the network reads the original solver at steps 2, 4 and 6. At each blank let q be the probability of its favorite digit, p the original model's probability of that digit, both normalized over the nine digits. Choose the top four by q(q − p). Give both copies these temporary clues. Where TRM's top two remaining masses are closest, give A the proposal network's favorite digit and B its runner-up. Each copy spends one step with the five extra clues and one step on the original input. We call the last prediction its response.
2. **Preserve the original.** Save the most confident grid, scored by mean leading digit mass on original blanks. Only the original solver's state continues. After four more ordinary steps, the same network produces its usual step-ten estimate from steps 6, 8 and 10. The extra computation acts only on eligible puzzles. No choice of grid, threshold or score here uses the true answer.
3. **Change the second proposal.** The [new 19,778-parameter network](model.py) sees the clues, the original trajectory at 6, 8 and 10, both proposal distributions, actual guesses and permitted responses. Compare each response with the unmodified solver at eight, matching elapsed steps. Carry the probability change of the disputed digit at every cell in its own memory. Two arrays of 9 digits × 81 positions × 32 channels exchange information for four tied updates. Each update uses position maps from training solutions, other digits here, the opposite memory and learned feedback from the last private beliefs. Decode a correction to the original step-ten logits using the mean and absolute difference of the two states and the mean of their private scores. The original weights stay fixed.
4. **Try the revised digits.** Reapply exactly the same five-clue rule with the revised probabilities. Run two new copies from the original step-ten state. Only released predictions compete with the best saved answer. Subsequent purchases alternate four ordinary steps with an ordinary one-cell pair. Final correctness requires every native token in every position to match. We never replace the solver's answer with an auxiliary prediction.

**Training.** Generate [histories](BANK.md) using the actual first policy on 196,608 new Sudoku-Extreme training-file originals. Use all 27,198 funded training decisions, including 266 where either the prior archive or a first copy was already correct. On 16,384 separate calibration puzzles, 2,294 reached the trial. Use true digits during training, weighting the blanks, attempted cells and pivot 80/10/10. Apply cross-entropy to the joint and two private predictions (80/10/10) at rounds two and four (30/70). The loss does not optimize the top-four rule or backpropagate through TRM. Select the epoch with lowest ordinary joint calibration loss across blanks.

All ten variants had the same opportunity. Each seed (101, 151, 211) used the same initial parameters and sequence of 24 shuffles across variants, for 5,112 updates per fit at batch 128. All selected epochs fell between 21 and 24. Mean paired calibration loss at epochs 1, 8, 16, 20 and 24 was 1.06494, 1.05277, 1.04661, 1.04543 and 1.04501. The last gains were small. This is a fixed training budget. The [training files](evidence/train-cluster.json) bind all learning curves, selection, gradient norms, changes after rounding, swapped-lane, relabeling and masked-input checks. Training and evaluation ran only on Isambard.

## The full comparison

Every trained variant knows the guesses and ordinary predictions. Both first copies always run and remain available to the selection and stopping logic. The guesses-only network receives the ordinary step-eight masses twice. Its stronger partner replaces the two responses by a flatter and sharper view of those masses. Other fits see only A, only B, one selected by fewest mismatches with the temporary clues and then confidence, the mean, the higher and lower masses at each digit, a random association of responses to guesses, or a matched pair processed independently until the last decision. A separate intervention reverses only the responses at inference in the fitted paired network.

Three further policies probe cheaper or simpler strategies. Forbid repeats masks the previous cell–digit attempts before choosing again. Rotation keeps A fixed and uses the separately trained parent-47 for B. Conditional serial pays for B in the first round only if the archive after A is below 0.98. This last policy can redistribute the saved steps and changes the population reaching the next trial.

The primary required gains over **all three** of the previous policy, guesses alone and the two synthetic views, each with a positive lower bound and a gain in every fit. The stronger decisions additionally require immediate exact recovery and final improvement over predeclared groups of rivals. See [the full decision rule](TEST.md). The application endpoint includes every one of the 81,920 new puzzles, including those that stop before the second trial. All fits face the same 81,920 puzzles. We never count the three repetitions as different puzzles.

| Policy | Whole grids by fit | Mean solved | Paired wins | Paired losses | Paired minus policy, points [95% interval] |
|---|---:|---:|---:|---:|---:|
| Both, aligned | 78,386 / 78,385 / 78,341 | 95.667% | — | — | — |
| Previous policy | 78,349 | 95.641% | 388 / 385 / 367 | 351 / 349 / 375 | +0.026 [−0.042, +0.092] |
| Guesses only | 78,388 / 78,353 / 78,373 | 95.668% | 274 / 300 / 269 | 276 / 268 / 301 | −0.001 [−0.046, +0.045] |
| Two synthetic views | 78,376 / 78,381 / 78,368 | 95.673% | 291 / 298 / 286 | 281 / 294 / 313 | −0.005 [−0.050, +0.039] |
| Only A’s response | 78,337 / 78,371 / 78,340 | 95.641% | 267 / 234 / 246 | 218 / 220 / 245 | +0.026 [−0.011, +0.063] |
| Only B’s response | 78,370 / 78,351 / 78,344 | 95.648% | 257 / 253 / 243 | 241 / 219 / 246 | +0.019 [−0.014, +0.053] |
| Chosen response | 78,361 / 78,367 / 78,354 | 95.655% | 255 / 247 / 245 | 230 / 229 / 258 | +0.012 [−0.026, +0.049] |
| Mean response | 78,337 / 78,356 / 78,335 | 95.633% | 296 / 245 / 250 | 247 / 216 / 244 | +0.034 [−0.008, +0.075] |
| High and low per digit | 78,338 / 78,383 / 78,366 | 95.657% | 258 / 209 / 230 | 210 / 207 / 255 | +0.010 [−0.033, +0.052] |
| Random pairing | 78,377 / 78,357 / 78,370 | 95.664% | 203 / 198 / 180 | 194 / 170 / 209 | +0.003 [−0.028, +0.035] |
| Reversed after fitting | 78,389 / 78,381 / 78,344 | 95.668% | 132 / 122 / 136 | 135 / 118 / 139 | −0.001 [−0.030, +0.028] |
| Combine at the end | 78,338 / 78,355 / 78,387 | 95.654% | 258 / 239 / 209 | 210 / 209 / 255 | +0.013 [−0.026, +0.054] |
| Forbid repeats | 78,020 | 95.239% | 601 / 605 / 565 | 235 / 240 / 244 | +0.428 [+0.358, +0.499] |
| Different proposer for B | 78,342 | 95.632% | 406 / 394 / 388 | 362 / 351 / 389 | +0.035 [−0.035, +0.107] |
| Conditional first B | 78,381 | 95.680% | 371 / 367 / 352 | 366 / 363 / 392 | −0.013 [−0.079, +0.052] |

The table uses seed order 101 / 151 / 211. A fixed comparator has one score. Wins and losses count grids correct for only one side of each paired comparison. Each interval averages the three differences per puzzle before resampling 80 intact waves 10,000 times with replacement. This preserves the 64-puzzle pools that share a budget. Intervals describe test variation conditional on these three fits and a **single** upstream network and solver. Secondary comparisons have no multiplicity correction.

![Paired changes with 95% intervals](differences.svg)

## Where the advantage went

[Results](evidence/report.json) · [Diagnostic breakdown](evidence/diagnostics.json) · [Paired transitions and resource audit](evidence/pathways.json)

Of 23,319 first trials, 11,328 puzzles received a second one. On 11,206, both initial answers and the best saved answer were wrong. We calculate blank loss across 641,327 blank positions on the full eligible set. Remaining columns concern the common failures only, using means over fits. “All five” means at least one of the two proposed assignments was fully correct. “Exact copy” means a correct released grid, regardless of which one the solver chose. Neither event implies the other.

| Policy | Blank loss | All five guesses correct | Exact copy | Correct after selection | Correct at end | Paired minus policy on exact copies, points [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Both, aligned | 1.03706 | 3115.7 | 2287.7 | 2287.7 | 7702.7 | — |
| Previous policy | 1.07165 | 2440.0 | 2030.0 | 2028.0 | 7681.0 | +2.299 [+1.512, +3.092] |
| Guesses only | 1.05186 | 3027.3 | 2188.7 | 2188.3 | 7703.3 | +0.883 [+0.352, +1.404] |
| Two synthetic views | 1.05162 | 3003.3 | 2207.7 | 2207.7 | 7707.0 | +0.714 [+0.214, +1.212] |
| Only A’s response | 1.04462 | 3022.3 | 2221.0 | 2220.3 | 7681.3 | +0.595 [+0.160, +1.041] |
| Only B’s response | 1.04504 | 3066.0 | 2253.3 | 2253.3 | 7687.0 | +0.306 [−0.095, +0.700] |
| Chosen response | 1.04577 | 3047.3 | 2223.3 | 2222.3 | 7692.7 | +0.574 [+0.140, +1.002] |
| Mean response | 1.04084 | 3063.3 | 2246.3 | 2246.0 | 7674.7 | +0.369 [−0.021, +0.762] |
| High and low per digit | 1.03919 | 3077.3 | 2246.3 | 2246.0 | 7694.3 | +0.369 [−0.036, +0.769] |
| Random pairing | 1.03790 | 3109.3 | 2269.0 | 2269.0 | 7700.3 | +0.167 [−0.113, +0.444] |
| Reversed after fitting | 1.03826 | 3071.7 | 2278.7 | 2278.3 | 7703.3 | +0.080 [−0.239, +0.393] |
| Combine at the end | 1.03849 | 3098.3 | 2275.0 | 2275.0 | 7692.0 | +0.113 [−0.238, +0.457] |
| Forbid repeats | — | 439.0 | 1498.0 | 1498.0 | 7352.0 | +7.047 [+6.198, +7.848] |
| Different proposer for B | — | 2337.0 | 2165.0 | 2161.0 | 7674.0 | +1.095 [+0.274, +1.925] |

The paired module changed the second guesses relative to guesses alone on 9,342 / 9,362 / 9,480 funded puzzles. It reduced per-blank log loss by 0.01481 [0.01299, 0.01668]. On the common failures it gained 49 / 115 / 133 immediate exact grids over guesses alone and 75 / 71 / 94 over the synthetic views. Of 3,754 cases where both first disputed guesses were wrong, immediate gains over guesses alone were +0.62 points [−0.26, +1.53]. Among 8,667 cases with a common error the corresponding estimate was +0.86 [+0.24, +1.46]. These subsets overlap.

**The rival caught up.** Count puzzle–fit cases across all three fits on the same common failures. When the immediate archive was right for paired alone (2,691), both policies finished correct in 1,960 cases, only paired in 730 and neither in one. In the reverse direction (2,393), both finished correct in 1,668, only guesses in 722 and neither in three. The saved lead of 298 therefore became eight. When both archives started wrong, paired later won 113 and lost 123. No net difference came from outside the common failures. Across the whole population the net was −2 over the three runs. There were 18 wins and 20 losses where the proposed digits did not change and another puzzle in the same pool changed the budget. The evidence supports earlier recovery. It does not show a gain in the final repertoire of solved grids.

**Exploratory shorter search.** End immediately after the second pair, a maximum of 18 active steps per puzzle. Keep the final grid for every earlier exit and use the immediate archive for recipients. This is exact because no other row can receive further work. Paired solves 72,958 / 72,952 / 72,956 (89.057%). It gains +0.318 points [0.210, 0.426] over frozen, +0.122 [0.049, 0.194] over guesses and +0.097 [0.029, 0.166] over synthetic views. B alone, reversed responses and late fusion remain competitive. All three trained policies spend 685,116 active TRM steps and 701,696 padded ones, about 109.91 GMACs per puzzle including readers. No short-horizon clock was measured. This analysis came after observing outcomes. The full search remains primary.

### Individual puzzles

* Row 99 was the first paired gain over frozen at seed 101. Guesses alone, synthetic views and crossed responses also solved immediately.
* Row 4,441 was the first stringent witness. At cell 73 both initial disputed digits (1 and 8) were wrong. In the second trial paired and guesses alone differed only in B’s proposed digit there. The change to 4 completed a correct set of clues and B solved. The nine specified rivals in [TEST.md](TEST.md) all missed at both stages. This happened on 10 puzzles at seed 101. Other paired fits missed this example. The randomized fit at seed 151 solved it. Separate-assignment randomized fits can infer the likely association.
* Row 214 went the other way. The frozen policy solved in 18 steps. The new reader kept the second disputed digits at seed 101, changed two common clues and both copies failed. All three paired runs spent 126 steps without solving. See the [archived traces](evidence/report.json). All indices start at zero.

## Measured cost

Each pool of 64 starts with six steps per puzzle and has a total allowance of 1,024 active TRM steps. A puzzle can spend up to 126. A puzzle stops at six if all blank leaders have been stable since step four and every blank leader exceeds 0.90. After a purchase it retires at 0.98 mean confidence. Active rows compete on current original confidence. One pair executes two sibling branches of depth two, four active steps. With simultaneous siblings but a barrier after each purchase, the longest possible standard schedule has 66 original steps and 15 pairs, or 96 sequential TRM rounds. The conditional serial policy can add two more rounds. Propagation within the old and new auxiliary networks takes eight and four tied updates respectively, charged separately.

Each measured policy solved all 80 waves independently on one GH200 per process. Order within wave was randomized, with warm-up outside the measurements and CUDA synchronization bracketing the entire solve through transfer of the output grid. We measure mean elapsed seconds per wave. Policy comparison timings exclude loading, initialization and offline label scoring. Physical work includes width-64 padding and all proposal calls. One GMAC is one billion matrix multiply-accumulates. Counts per padded row are 12,816,243,200 per TRM step, 216,553,824 for the prior reader and 110,714,688 for the correction. Pointwise operations, ranking, dispatch and selection contribute to elapsed time. The other policies have two or three standalone checks each and do not support speed claims.

| One policy, one fit | Solved | Active TRM steps | Padded TRM steps | Paid GMACs per puzzle | Seconds per 1,024 | Difference from previous, ms [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Both, aligned | 95.686% | 1,142,256 | 1,357,440 | 212.497 | 5.684 | 1 [-25, 29] |
| Previous policy | 95.641% | 1,144,224 | 1,358,976 | 212.717 | 5.683 | — |
| Guesses only | 95.688% | 1,141,196 | 1,354,496 | 212.036 | 5.672 | -11 [-38, 17] |
| Different proposer for B | 95.632% | 1,141,976 | 1,358,720 | 212.716 | 5.697 | 15 [-5, 35] |
| Conditional first B | 95.680% | 1,132,758 | 1,351,296 | 211.515 | 5.652 | -31 [-38, -24] |

![Accuracy, actual matrix work and time](performance.svg)

**The simple scheduling result.** Comparing conditional first B to the original policy is secondary. Both depend on the same original proposer, so there is one paired result. It gained 32 and lost zero (+0.039 points [0.024, 0.055]). Serial skipped B 7,999 times. Of these, 7,979 were correct in both schedules and 20 failed in both. The exact same 11,328 rows qualified for step ten, with identical proposals and immediate outcomes. Of the 15,998 active steps saved, 4,532 went to 1,084 other puzzles in 413 pools. All 32 gains used four extra steps, 26 in later pairs and six in ordinary steps. In the first winning pool, rows 1,989, 1,991, 1,999 and 2,021 each freed two steps. Rows 1,993 and 1,998 went from 62 to 66. Row 1,998 newly solved. This small gain depends on the way work is pooled. It does not guarantee that skipping B is safe. Maximum sequential rounds increased from 96 to 98. Measured time fell in 68/80 waves.

**Compute.** Four [history jobs](evidence/bank-cluster.json), five [training jobs](evidence/train-cluster.json) and five [evaluation jobs](evidence/evaluate-cluster.json) consumed 656, 2,203 and 4,292 allocated GPU-seconds respectively. Total 7,151 seconds or 1.986 GH200-hours. Longest 870 seconds. Peak five outstanding. Peak PyTorch allocation was 0.86 / 15.01 / 4.74 GiB by stage. Evaluation peak includes the joint run and all loaded fits. No jobs from this study remain. The tests use separate internal splits from the training file. Pretraining overlap is uncertain. No official benchmark result, generalization to Maze-Hard or claim against other backbones follows from these numbers.

**Decision.** Keep the previous proposer with the conditional first pair as the live benchmark. Try a paid return to the saved step-ten state when a later puzzle is still unsolved. The [review](REVIEW.md) explains why a second proposal with no access to responses is essential.
