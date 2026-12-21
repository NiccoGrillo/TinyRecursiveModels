# Frozen Maze-Hard scoreboard

This is a retrospective benchmark of fixed systems. Earlier studies examined
all 1,000 public test mazes. No official labels, previous outcomes or generated
test files enter deployment. The model family and method list reflect earlier
research choices. Ranking the measured rows is descriptive.

## Inputs and scoring

The official [test file](https://huggingface.co/datasets/sapientinc/maze-30x30-hard-1k/blob/549754de3d67eebe57b6b22c7d226b9412d55b07/test.csv)
is checked byte-for-byte before using all 1,000 layouts in CSV order. Each is
one 30 × 30 maze in the supplied orientation. Input and output tokens use the
[EBR release](https://github.com/wwillchen/ebr/tree/5036bda850a3db12f0db381935d1a4cbbfda9c30)
alphabet. Return an unmodified decoded grid. No puzzle rules, inference-time
verification, clue restoration or test-time fitting.

**Primary score** is the percentage of predictions matching the entire stored
answer grid. We also report the authors' shortest-path score, which accepts
other optimal paths, and our strict version that additionally checks that the
rest of the puzzle is preserved. These three measures use the same returned
grid. All decisions from both runs are sealed before decoding test answers.
Each rate averages two deployments on the same 1,000 puzzles. Report 2,000
decisions and retain both separate rates. The sample contains 1,000 distinct
puzzles. Gains and losses count changes of correctness on matched puzzles and
streams. No statistical superiority is implied by ordering the methods.

## Models and compute

Public EBR uses the original 50,000-update moving-average weights trained on
1,000 Maze-Hard examples. The two continued checkpoints each add 12,000 updates
from a 32,768-maze generated pool. Each frozen reader was separately trained
for 9,600 updates on 16,384 additional layouts labeled for route correctness.
A reader returns just one complete candidate. The selective policy uses
logistic forecasts trained on these same reader-training layouts. No new
training occurs. Source, weights, data and device identifiers are in each
receipt. Model origins are documented in the [training guide](../submission/atlas/guide.py).

We fix the methods and pairings in [maze.py](maze.py) before launch. The two
streams pair solver and reader seeds 17 and 53 respectively. Public EBR
uses the same weights twice with different draws. For a two-model search,
the other continued solver uses the opposite seed. A mixed search uses the
first continued model for four starts and the unmodified public solver for
four. Every reader deployment uses one reader, never an ensemble.

* The public one- and five-start runs use 16 segments of 21 energy descent
  steps, noise scale 0.4, initialization scale 1, step size 250 and no early
  stopping. Choose the lowest final energy for five starts. The authors'
  [reference code](https://github.com/wwillchen/ebr/blob/5036bda850a3db12f0db381935d1a4cbbfda9c30/evaluators/maze.py)
  reports the first of five for one start. We retain that statistic separately
  and run an independent width-one implementation for the timed row. Batch
  size, seeds and draw packing differ from their default 1,000-maze batch.
  These are our re-evaluations of one checkpoint, distinct from a paper average.
* At eight starts, 42 steps cost 336 solver updates per maze. At 168 steps
  they cost 1,344. The early reader and early energy rule see eight grids.
  The final energy control sees only the last eight. Archive rules select from
  24 grids emitted at 42, 84 and 168. Intermediate readouts add no solver
  steps. Ranking time is included. The fixed grid mode breaks ties as in
  [the confidence controls](../native_comparison/CONFIDENCE.md).
* Selective depth extends all eight starts on five mazes per full batch
  after step 42, ranked by predicted repairs minus predicted regressions.
  In the last eight real rows only two continue. The eight padding rows are
  never allowed to compete with real layouts. Three dummy continuations
  preserve the original kernel shape. Across 1,000 mazes, 312 continuations
  give mean depth 81.312 and mean work 650.496 updates per real maze. The
  maximum is 168 steps on any trajectory and 1,344 updates per maze. Including
  padding the GPU processes 63 batches × 16 × 651 = 656,208 solver updates.

## Timing and evidence

Use one GH200 and bfloat16 solver arithmetic. Each method warms on one
generated development batch per deployment. Each timed measurement starts
from a GPU-resident puzzle batch and ends with a selected GPU grid. CUDA is
synchronized at both ends. Include initialization, descent, decoding, ranking
and routing. Exclude checkpoint loading, input transfer, warm-up, validation,
output transfer, storage and scoring. Every timed call performs the method
from scratch. Rotate execution order by batch. Predictions come from those
same timed calls. No reuse of another method's prefixes or readouts.

Use batch size 16, 62 full batches plus 8 real layouts padded to 16. The
main ms/maze divides summed time including padding by 1,000, averaged over
deployments. The receipt also reports the 992-real-row, full-batch-only
rate. Seconds cover one pass over the benchmark averaged across deployments,
separate from total job wall time. Neither time is single-request latency.

Stage with `python -m experiments.official_eval.maze_stage DEST` from the
repository root. Run `python -u maze.py ROOT RUN OFFICIAL_TEST_CSV` from
DEST with the same container and data mounts as the native comparison, an
empty writable Slurm job directory and a read-only test file. Retrieve
`score.json`, `timing.json`, `environment.json`, `sealed.json` and
`outcomes.npz` for offline verification. Leave grids and checkpoints on
Isambard.
