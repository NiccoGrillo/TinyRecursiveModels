# C11 · Learn what the first four attempts missed

23 December 2026 · Fixed before fitting · Exploratory, repeatedly examined Maze-Hard benchmark

## Prediction and decision

For mazes on which four ordinary attempts all miss a valid route, a generator that can see their errors indirectly through their predictions should contribute more new routes than four fresh attempts. It must also preserve enough existing successes for the gain to survive on all mazes. No correctness flag is available at inference.

The primary comparison is **Peer Team versus eight ordinary starts**, on the fraction of all decisions that offer a strict route among eight. Strict accepts any shortest path preserving all other cells. Require a positive change for each of the three deployed EBR seeds and a positive lower bound of a paired 95% interval. A system improvement additionally requires the same result for actual strict returns of the frozen local reader. A generator-only improvement justifies investigating retrieval while withholding a system claim. If neither improves, do not scale this configuration on the strength of a conditional rescue rate. Report every variant. No choosing a primary retrospectively.

## Four matched fits

| Generator | Sees protected predictions | Training objective |
| --- | --- | --- |
| Solo | No | Mean reference loss |
| Solo Team | No | Group loss |
| Peer | Yes | Mean reference loss |
| Peer Team | Yes | Group loss |

Train only on the 1,000 supplied training mazes and their reference grids. Use [C7 fold teachers](C7_FOLDS.md) 9834158, 9834255, 9834261 and 9834265. Each saw the other 750 mazes. The generator learns on each teacher's 250 omitted mazes. The four frozen teachers cost 200,000 prior updates. None is deployed. The original solver practically memorized its training set, making late in-sample four-way failures scarce. A model trained across frozen solvers must transfer through a common interface. Test data, generated puzzles, route checks and reader rewards are excluded from training.

Each fit runs 8,000 updates with 12 distinct mazes per batch, rotating folds for 96 passes over each omitted set. Use identical initialization (110017), order (110053), noise and gates across loss comparisons. At step t use 711000000 + 10t for four native donors P, plus two for the four auxiliary starts. Each group uses the following seed for descent noise. Replay each auxiliary with identical starts and noise without the intervention (N) and with it (A). Training costs 12 × 42 descents per maze visit plus derivative work. Use native forward values, truncated gradients on the final seven descents of A only, AdamW with betas .9/.95, decay .01, norm clip one, 400-step warmup to .0003 then cosine to .00003. Final EMA .995 only. Checkpoint every 400 updates. An interrupted allocation may resume the identical stream. No performance-based extension or early stopping.

## Architecture

First solve four ordinary attempts on the full input. Keep all four unchanged. Each of four new noisy starts receives a learned field from step one. For each cell the generator reads the input symbol, the four predictions' mean one-hot vector minus the input, its assigned donor minus the mean, and a query ID. Solo replaces both differences by zero. A 48-channel residual convolutional network with dilations 1, 2, 4, 8, 1 predicts a local score and two centered vectors of symbol coefficients. Softmax the scores across new starts at each cell. Multiply each proposed change by 0.25 + 3 times its share. The mean multiplier before bounding is one. A zero proposal remains zero.

Use each EBR's input embedding and decoder rows for the five nonpadding symbols, individually normalized to unit RMS. Project the ten coefficients through those directions with gain 0.75 / √10. Divide the resulting vector u by √(1 + RMS(u)² / 0.20²) at each cell. This changes the input embedding inside the scalar energy at descents 1–39. Use original embeddings for 40–42 and for final energy. The last three steps let the original solver settle. No extra inference step, route feature, symbolic rule, pruning or hidden target. The interface assumes aligned input and output symbols on a grid. Four auxiliary attempts still have independent noise. We learn 105,888 parameters per fit.

## Training signal

For each whole candidate j, let E_j be summed StableMax negative log likelihood under the reference and U the average of those four costs. Solo and Peer minimize mean U per cell. Team variants retain half this loss and add half a weighted average of the following puzzle cost per cell. Give fourfold weight to puzzles where all four donors miss the reference and unit weight to the others. Normalize by total weight.

1. If any donor is exact, use U.
2. If all donors miss and at least one N is exact, average E_j plus 0.5 times the summed token KL from N to A over those exact N slots. This protects useful starts with the same noise.
3. If all eight native attempts miss, give each whole A a detached weight proportional to exp(−E_j/T), T decreasing linearly from 16 to 4 total nats. If any A is exact, restrict this credit to exact A. Multiply each cell's loss by 1 + 2d², where d is the fraction of donors wrong there. Sum cells per attempt and average across attempts with the detached weights to obtain S. Use 32 log(1 + S/32) to limit the influence of extreme misses.

This supervised proxy can penalize a different valid route. No exact or strict checker gates a decision at inference. The plain objective, Solo Team and the protected-hit accounting guard against mistaking a generic quality improvement for cooperation.

## Frozen evaluation

Deploy each fitted generator unchanged on the three original full-data EBRs (17, 53, 107) with their own A3 local readers. Use each of the 1,000 public test mazes, three matched MIX1 draws per solver as in C9, with identical starting states and noise across policies. Each decision uses two successive groups of four, 42 steps per trajectory, depth 84 as executed and 336 total. Use batch 16 and synchronized GH200 times including both groups and the reader. Measure both other independently trained EBR partners and ordinary sampling again. Verify native control counts. Freeze every choice and its digest before opening held-out answers. A replay mismatch suspends claims.

Resample 1,000 whole mazes 50,000 times for unconditional strict comparisons and 10,000 for conditional ratios. Keep all nine observations of a maze together. Results are conditional on three solver fits and one shared generator fit per arm. Report exact, strict and relaxed shortest success, strict retrieved given available, gains, losses, sole successes lost, rescues after the protected four fail, incorrect switches, and the same reader with constant energy. Only the original energy-aware reader counts for the primary system comparison.

Secondary tests include Peer Team vs Peer for the group objective and vs Solo Team for donor access. An extra check supplies Peer Team with four other predictions for the same maze from the next draw, cycling through all three, while preserving the original four candidates and auxiliary noise. Only attribute targeted use of the particular attempts if the intact group beats both this swap and Solo Team on strict availability. A failure to distinguish rare swap changes can leave this question open. Repeat query zero with donor identity preserved, flatten spatial shares to uniform, and recombine six ordinary starts with the last two Peer Team starts. These diagnostics assess sensitivity. Swap and recombination have no standalone live latency.

Use four single-GH200 jobs with nine-hour limits and a dependent evaluation on one GH200 for at most five hours. Count all five requests including waiting jobs. Do not retrain the reader or alter any prior study.
