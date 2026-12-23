# C10 · Can learned changes in the solver find more strict solutions?

Frozen 23 December 2026 before fitting. Exploratory, one fixed solver training seed. We have already examined this public benchmark in earlier studies.

## One primary comparison

On the standard Maze-Hard 1,000 test mazes, compare **Slots** to the same frozen EBR producing eight ordinary stochastic starts. Each deployment sees eight complete final candidates. A success for the generator is at least one route that passes the strict checker in width_grade.py, even when the path differs from the reference. The effect is the paired change in the fraction of such deployments. Require the lower end of a two-sided 95% paired bootstrap interval to exceed zero before calling the coverage gain persuasive for this fit. Always show the absolute gains and losses.

A better generator alone is insufficient to claim a better system. Separately report strict success of the single grid selected by the fixed local A3 reader and its paired interval. Require a positive lower bound there for a claim of improved end-to-end accuracy. Report the conditional retrieval rate (strict returned / strict available), numerator, denominator and misses, including outcomes when both policies had a strict grid. Report a null rate for an empty denominator. Show exact reference match and relaxed shortest-path scores secondarily. All other contrasts are diagnostic. Do not select a winning arm by the largest test number.

## What changes during learning

Use the verified EBR fast Maze-Hard seed 17 job 9772335. It trained 50,000 updates on the original 1,000 training mazes. No additional puzzles, held-out grades, route rules or reader decisions enter generator fitting. At each of the ten successive solver EMA snapshots from 5,000 to 50,000 in steps of 5,000, freeze the EBR weights, reset recurrent carries and train only the generator for 5,000 updates. Carry optimizer state and generator EMA across stages. Earlier solvers leave mistakes to learn from. Check all native tensor digests at each boundary. Score only the final generator EMA and final solver EMA.

Use EBR's native training segments, noise, halting, individual reference loss and convergence supervision. Assign the persistent row index modulo four to the query. The objective rewards successful individual attempts. It does not directly optimize which mistakes the other attempts make. Any additional coverage has to be measured. Use 64 rows, seed 17 and shared generator initialization 1017017. Use AdamW with betas .9 and .95, weight decay .01, norm clip 1, peak learning rate .0003 after 500 updates, cosine decay to a tenth and EMA .999. This costs an additional 50,000 updates per variant after the original EBR fit. The reader is the frozen seed 17 A3 local model from job 9787808.

| Arm | Input to query network | Query signs across four additional starts |
| --- | --- | --- |
| Static | Uniform symbols and coordinates | One repeated |
| Board | Maze and coordinates | One repeated |
| Codes | Uniform symbols and coordinates | Four different |
| Slots | Maze and coordinates | Four different |

All four add 46,976 learned parameters to the same 1,773,064-parameter solver. A small convolutional network and query pool features into four rank-16 vectors, one per attention or MLP output projection in the two energy blocks. Signs come from four Hadamard rows. A learned magnitude between 0.5 and 1.5 precedes unit RMS normalization. For projected output u, use u + 0.125 sqrt(256/16) U diag(g) V u with unit columns of U and unit rows of V. The change is inside the scalar energy differentiated by the solver. Query signs are a structural bias. A distinct sign pattern is no guarantee of a useful alternative solution.

## Matched evaluation

Use three fixed MIX1 draws, adding 100,000,000 per repeat, on every maze in file order. Keep all draws together when resampling 1,000 mazes (50,000 draws for differences in means and 10,000 for conditional ratios). The 3,000 decisions give three observations per maze. They do not measure solver-seed uncertainty. No tuning on evaluation labels. Commit grids, selections, masks and hashes for all draws before opening test answers. Replay ordinary EBR and check identity of protected grids. Check zero-gate parity and the warm replay on GPU.

* Keep the first four starts native for every arm. Keep the four other independent initial states and all subsequent noise matched by slot. Each path takes 42 descents in the original 30+12 schedule. Total work is 336 descents per maze, serial depth 84 in this two-group implementation. Measure synchronized end-to-end live latency on one GH200, batch 16 including padding, with warmup, off-line checks and secondary selectors outside the timed interval. Report the generator overhead. No early stopping or extra starts in any deployed arm.
* For every C10 grid use the original EBR to measure final energy on its latent. Keep the reader fixed. Compare to ordinary sampling, plus the same first four paired with seed 53 or 107 using those solvers' native energies. Also log voting, lowest energy and the local reader given a constant energy feature.
* Compare Slots directly to Board and Codes. Rotate maze context by one real row within each batch for a wrong-context control. Repeat each of the four Slots queries across all four new starts, then form all four cyclic assignments from those same 16 proposals. One cycle must reproduce Slots. Compare mean strict availability and return of the cycles versus the four repeated panels by maze. These reassemblies have no standalone latency.
* For Slots only, compare full intervention, delayed onset and iterative protection. Delayed begins all four changes after seven native steps. In the protection condition, after step 7 leave the lane with the smallest relative last latent displacement on native dynamics. After 21 retire the next least-moving active lane from modulation. Keep its actual state. Run a matched random policy with the same counts, 3 then 2 active. Resolve ties by first slot. Never delete or duplicate a start. The movement rule is a heuristic test of where to intervene. It saves no solver steps.
* Decode ordinary auxiliary grids at steps 7 and 21 off the clock. Track strict successes at 42 that were still absent at each earlier observation, how many were lost by slot, how many losses were covered by another slot and how many deployments lost their last solution. Passing on a different native slot is a rescue for the bank even when the original path was harmed.

Run four independent one-GH200 fits with 9-hour limits and a single 4-hour one-GH200 scorer dependent on successful verified fits. No extra seed sweep in this round.
