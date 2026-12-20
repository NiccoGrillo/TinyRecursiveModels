# Which mazes should get more reasoning?

**20 December 2026 · Retrospective planning calculation.** The [locked study](OUTCOMES.md) established that a small supervised reader could choose a shortest route more often after 42 steps than energy ranking after 168. Giving the same reader all 168 steps still added 0.885 percentage points. Before designing another model, we asked how much of that gain we could recover by concentrating solver work on a minority of mazes. This analysis reuses the known test outcomes. It is separate from the primary comparison and does not provide a fresh confirmation or a measurement of adaptive latency.

## The simplest useful rival

Use the original batches of 16 mazes. Run eight attempts per maze to 42 steps and choose one grid per maze with the individual reader. Give exactly five of the 16 mazes 126 more steps per attempt. For those five use the same individual reader over all 24 nominations. Keep the early answer for each of the other eleven. There is no cross-maze exchange of solutions, only competition for five slots. We tried two ways to decide.

* **Reader.** Continue the five mazes with the lowest score on the chosen early answer. Scores were optimized for ranking candidates within one puzzle. Using them across puzzles is a heuristic.
* **Energy.** For each maze take the lowest energy among the first eight answers. Continue the five mazes with the highest of these minima. The final selector is still the learned individual reader. Both policies use the same available solver outcomes.

Both use an average of 8 × (42 + 126 × 5/16) = **651 descents per maze**, or **48.44%** of the 1,344 in the full run. Each continued maze still needs 168 serial steps. Smaller batches can leave the GPU underused. A proportional speedup does not follow from these counts.

| Policy | Mean solver descents | Shortest route | Reference exact |
|---|---:|---:|---:|
| Stop all at 42 | 336 | 97.586% | 93.771% |
| Continue five uniformly at random, expectation | 651 | 97.863% | 93.937% |
| Continue five by energy | 651 | 98.300% | 94.205% |
| Continue five by reader score | 651 | 98.335% | 94.164% |
| Continue all to 168 | 1,344 | 98.471% | 94.304% |
| A correct answer exists among eight attempts at 42 or 84, upper bound | 672 | 98.236% | 95.547% |

In the last row, the upper bound applies only to the same eight trajectories read at those two times. With fewer descents, concentrating work gave +0.099 points [0.037, 0.162] against that bound on shortest routes. This comparison says nothing about 16 independent attempts at 42, well-chosen intermediate clocks, or alternative generators. The ranking of policies also depends on which definition of success is used.

The reader rule recovered 986 early errors at the cost of four new errors. Always going deep recovered 1,169 and introduced nine. The selective policy therefore retained 982/1,160 = **84.7% of the net gain**. Against full depth it won five and lost 183, −0.136 points [−0.175, −0.098]. Against the energy rule it gained 145 and lost 99, **+0.035 points [−0.010, 0.082]**. Reference exact moved −0.041 points [−0.096, 0.014] against energy. The evidence supports testing selective computation. How to select cases remains open.

## Why this replay is informative and limited

The [scoring program](longscore.py) recorded short choices in a separate call using only the early inputs. We read the corresponding raw scores from the first eight columns of each **individual** reader's full, previously saved score array. Its [feature computation](../answer_archive/reader.py) treats each candidate independently. We exclude later columns, the full duplicate mask and all readers that pool across time. The selection archives precede the label join. A separate internal audit reproduced all routing masks and outcome counts. A deployment test still needs to verify standalone scores and decisions under compact execution. Different kernel shapes and draws can change trajectories.

Wins and losses refer to 131,072 repeated decisions from 16,384 layouts, two solvers and four reader fits. Each model makes its own decision. Whole batches compete for slots, so the descriptive intervals resample 1,024 batches 20,000 times, preserving all fits. The random row is the analytic expectation of a uniformly chosen five-element subset per batch. Only the step counts and the policy decisions have been simulated. All actual archived trajectories previously ran at full depth.

[Calculation](allocation.py) · [Results and paired intervals](evidence/allocation_check.json) · [Route masks](evidence/routes.npz) · [Original protocol](PLAN.md) · [Raw-score generation](longscore.py)

From the repository root, reproduce the arithmetic using just the shared masks and the original evaluation flags. To reproduce the masks, optionally use the private job directories containing the four original selections.npz files. The extractor checks all four recorded SHA-256 values before joining decisions to labels.

```bash
export PYTHONPATH=.:scripts OMP_NUM_THREADS=2
python -m experiments.history_control.allocation \
  --routes experiments/history_control/evidence/routes.npz --out "$PRIVATE/replay.json"
cmp "$PRIVATE/replay.json" experiments/history_control/evidence/allocation_check.json
python -m experiments.history_control.allocation --private "$PRIVATE_JOBS" \
  --routes "$PRIVATE/routes.npz" --out "$PRIVATE/rebuilt.json"
cmp "$PRIVATE/rebuilt.json" experiments/history_control/evidence/allocation_check.json
```
