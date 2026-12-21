# Official test evaluations

Open the [results notebook](../../docs/parallel_hypotheses/results.html) in a browser and select **Scoreboard**. The public files were examined in earlier research. These are retrospective measurements of fixed procedures. A strong result here is evidence about these benchmarks and trained weights. Generalization to fresh puzzles and independently trained models is a separate question.

## What was measured on 21 December

The [design](evidence/design.json) lists the methods and work counts. [Slurm accounting](evidence/jobs.json) identifies the jobs, their individual limits, runtime and state at the last check. Each uses one GH200. No training belongs to this evaluation. We report the complete benchmark split only. Test inputs, predictions, checkpoints, flags and private holdout IDs stay outside version control.

### Maze-Hard

See the [protocol](maze_protocol.md) for all 1,000 layouts. The [fourteen-method results](evidence/maze.json) average two deployments on each maze. A deployment returns a single grid. We measure the number of grids that match the reference exactly, the number marking any shortest path, and the number marking a shortest path while also preserving the input elsewhere.

| Choice | Exact | Grid-preserving shortest | Maximum depth | Solver steps per maze | ms per maze |
| --- | ---: | ---: | ---: | ---: | ---: |
| Public EBR, lowest energy of five attempts | 88.950% | 95.600% | 336 | 1,680 | 222.38 |
| Continued EBR, same five attempts | 91.450% | 95.600% | 336 | 1,680 | 222.71 |
| Continued EBR, most frequent of 24 grids | 92.300% | 96.800% | 168 | 1,344 | 178.08 |
| Continued EBR, reader on 24 grids | 93.000% | 98.150% | 168 | 1,344 | 178.34 |
| Continue five mazes per full batch | 92.950% | 98.150% | 168 | 650.496 mean | 103.65 |
| Four public and four continued attempts | 92.600% | 98.650% | 42 | 336 | 48.80 |

The public weights received 50,000 updates on 1,000 original training mazes. Our two continued solvers received 12,000 additional updates each using a pool of 32,768 generated layouts. The learned reader received 9,600 updates on predictions from 16,384 additional layouts labeled for correctness. Do not attribute the full 4.05-point difference between the public five-start system and our full reader to ranking alone. The most-frequent-grid comparison uses the same seeds and proposal procedure and gives +0.700 exact points. Each method regenerated its grids in its own timing run. The records do not establish bitwise equality of every intermediate candidate. Selective depth saved about 42% of time while losing one exact decision in 2,000. The descriptive paired interval includes losses larger than 0.10 points.

The separate [editor procedure](editor.py) uses a frozen reader trained without energy, eight original answers and, when enabled, four additional drafts. Each of four workers spends four rounds of revision. The editor networks were independently trained from scratch for 8,000 or 16,000 updates. Within each budget compare two copies of a worker’s own prediction history with the worker’s history and a peer’s. Use the no-editor row in this group as reference. Solver updates exclude the sixteen editor operations. End-to-end time includes them.

The [five matched methods](evidence/editor.json) used the same eight original answers on each deployment. At 16,000 training updates the private editor reached 92.350% exact in 44.239 ms, compared with 91.800% in 43.746 ms without revision. It gained 13 decisions and lost 2. At 8,000 updates both editors reached 92.000% exact. Giving the longer-trained editor a peer yielded 92.200% exact, a change of −0.150 points versus private revision with a descriptive 95% interval of [−0.400, +0.050]. Both long editors reached 98.000% grid-preserving shortest paths. These observations support the additional revision step and leave the benefit of a peer unresolved.

### Sudoku-Extreme

We checked the [original test CSV](https://huggingface.co/datasets/sapientinc/sudoku-extreme/tree/58942f96baeb572ca3127e2a9e9c70f330783d6b) and used all 422,786 rows in file order. Three partitions end at global batch boundaries except for the final partial batch. [Merged results](evidence/sudoku.json) require consecutive, disjoint ranges covering the entire split, the same code, weights and run parameters, and consistent paired counts.

We use the [gaoxin492 reproduction](https://huggingface.co/gaoxin492/TinyRecursiveModels-Sudoku-Extreme-mlp/tree/256f32fcbe7123e8bf8c449410773a5ad311dbc5) at step 16,275. Its training provenance and prior test exposure are documented in the [pilot](../../docs/PILOT.md). This is a different checkpoint from the original TRM paper. The 16-round inference must agree with the checkpoint’s own native evaluation on a development batch. The score is raw agreement on all 81 digits. No checker chooses the answer.

| Fixed method | Exact | Correct boards | Depth in rounds | Total rounds | Network calls | ms per board |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard TRM-MLP | 84.737% | 358,257 | 16 | 16 | 336 | 5.306 |
| Additional serial rounds | 87.056% | 368,061 | 26 | 26 | 546 | 8.608 |
| Branch at uncertain blanks | 88.582% | 374,511 | 16 | 26 | 546 | 8.661 |
| Two equivalent views | 89.220% | 377,208 | 13 | 26 | 546 | 8.741 |
| Two views and two guesses per view | 90.050% | 380,719 | 11 | 26 | 546 | 8.660 |

One TRM round invokes a shared two-layer module 21 times. Depth is the longest dependent chain. Work counts every call, counting shared computations once. The existing [inference policies](../branch_controls/policies.py) execute branches sequentially. The measured timings include this implementation cost. The two-view procedures exploit known Sudoku symmetries. Single-view branching combines probing an uncertain blank with confidence-based selection over nine grids. The serial baseline returns just its final grid. This comparison cannot attribute the improvement to branching, choice of blank or selection alone. A serial archive selected by the same confidence rule and a random-blank control would help isolate those effects. The two-view gain over two ordinary views also changes how much depth each path receives.

### Inference cost and intervals

For each method, warm the model, synchronize the GPU, start from device-resident inputs and measure through selection of one grid. Stop after GPU synchronization. Exclude startup, input transfers, copying predictions to CPU, storing them and grading. Timing is batched throughput in milliseconds per original puzzle. A full pass sums all processing time before dividing by the original row count. The two Maze streams are averaged. The Sudoku partitions are summed. No timing is a single-request benchmark.

For Sudoku, resample paired correctness indicators across boards using a multinomial bootstrap. For Maze, the additional descriptive analysis in [publish.py](publish.py) keeps both streams on a maze together and resamples whole batches for comparisons involving the allocation rule. Use 20,000 draws and report 95% percentile limits with fixed model weights. These intervals are unadjusted for multiple comparisons. The additional Maze pairs calculated after scoring are identified separately in the viewer. They measure puzzle variation, excluding model-training and hardware variation.

## Reproducing the measurements

From the repository root, `python -m experiments.official_eval.TASK_stage DEST` creates a fresh source directory. Replace TASK with `maze`, `sudoku` or `editor`. For Sudoku also copy `evaluate.slurm` and `queue.sh` into that directory and append their SHA-256 entries to `hashes.txt`. The two Maze stages include these files. The launcher now supports the editor in addition to the two original tasks. Each run retains the exact script and source manifest used.

On Isambard, each task has a private root named after the task. Place the code in `src/TAG`, the unmodified CSV in `official.csv`, the frozen input tree in `data` with its checksum manifest, and outputs in `jobs`. The Maze tasks also require their respective frozen reader directories and checksum manifests. Use the native-comparison input tree for Maze, the previous grid-reader tree for Sudoku, and the original revision-budget deployment layout with the 8k and 16k training directories for the editor. Set PH_SIF to the existing PyTorch 25.05 image. From the task root invoke `bash src/TAG/queue.sh TASK TAG SHARD` with shard 0 for each Maze job and 0, 1, 2 individually for Sudoku. Use one foreground issuer. The launcher checks prior submissions and counts outstanding jobs before requesting a GPU.

Record scheduler state in `evidence/jobs.json`. Retrieve only the files in the job’s `receipts.sha256`, the checksum file itself and `flags.npz` for Sudoku or `outcomes.npz` for Maze into private directories named by job number. Run `python -m experiments.official_eval.publish TASK JOB_DIRECTORY...` with every successful directory for the group. This verifies seals, timing and outcome counts, and saves the aggregate. Finally [rebuild the HTML](../submission/atlas/README.md) using the existing internal-campaign timestamp. The public scoreboard uses its own accounting time.
