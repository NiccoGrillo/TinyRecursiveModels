# Which extra computation is worth doing?

[Notebook, pp. 10–14](../../docs/parallel_hypotheses/notebook.pdf) · [Working paper](../submission/paper.pdf) · [Objections](../submission/OBJECTIONS.md) · [Launch and results record](RUNS.md)

The [previous comparison](../history_control/OUTCOMES.md) found a strong selection effect. An individual reader at 42 steps beat energy ranking at 168 on newly generated mazes. At full depth, even a perfect selector could gain only 0.0153 percentage points on the recorded candidates. The central question is whether information from the first attempts can also improve the next ones.

| Study | Trial and strongest simple alternative | What would support the claim? |
|---|---|---|
| Check scope | Apply the frozen reader to released EBR. On [Sudoku](../grid_reader/PLAN.md) train a separate reader and a scalar control on the same nine guesses. | Hold up across solver checkpoints. Separately, beat calibrated confidence on Sudoku, with serial TRM as the practical baseline. |
| Allocate work | [Run only five continuations](../live_budget/PLAN.md) per 16 mazes. Then [predict their value](../marginal_value/VALUE.md) on a separate split. | Improve actual throughput without an important accuracy loss. To establish predictive value, beat estimating which current answers are wrong at identical work. |
| Produce better guesses | [Two histories inform a fresh start](../paired_generation/LOCK.md). Train equal-size rivals with one history duplicated or no history. Keep every original attempt. | Improve both availability and selected success, survive fixed-width/depth rivals and show same-recipient benefits before selection. |

**Example.** A solver may be 90% likely to be wrong and have only a 1% chance of fixing a mistake. Another may be 30% likely to be wrong and fix half its mistakes. Ignoring harms, those are expected gains of 0.9 and 15 percentage points. The allocator also subtracts the probability of spoiling a correct answer. This example illustrates the distinction between uncertainty and usefulness.

**What could fool us?** A paired model could learn to perturb a start without using any earlier evidence. A positive interaction can also arise if either history alone is harmful. Compare the same recipient with both, either, neither and a spatially displaced record. Report reverse losses, ordinary restarts and the separately trained source-free and single-source generators. The one-wave eight-start timing is a speed reference. The two-wave restart policy has its own accuracy and timing. A further control using only anonymous votes would help distinguish spatial alignment from simple consensus.

### Provenance

All sources start from research revision `54b78e0`. Verify every staged code bundle from the repository root with `python -m experiments.decision_campaign.stage`. Add `--out "$STAGING"` to recreate the archived packages. The [manifests](packages) are the exact digests copied to Isambard, including the two identical filenames for the fit Slurm template. The actual two-seed submission script is [sequence.slurm](sequence.slurm). Each fit is a new process with a new seed, optimizer and output directory. No model was trained locally. CPU tests use synthetic fixtures.

Use the same [solver weights, image, generated inputs and external evaluator](../conditional_paths/REPRODUCE.md), the [archived training panels](../answer_archive/README.md) from 9673365 and the [private readers](../history_control/PLAN.md) from 9682669. The Maze tests inherit extra generator data and correctness supervision. They are separate from the official 1,000-training-maze regime. The [Sudoku checkpoint and input archive](../consequence_reader/REPRODUCE.md) are shared with earlier work. The original checkpoint's exposure to training-file puzzles is not established.

The three new Maze sets use the [same generator](../maze_transfer/generate.cpp). Start with the earlier private tree including `long-reader/test.csv` and `branch/{train,dev,test}.csv`. From the repository root, with the trained project's Python environment, regenerate each file and its [audit](data.py). The paths passed to `--exclude` are relative to the private tree, each followed by its saved audit.

```bash
c++ -O3 -std=c++17 -pthread experiments/maze_transfer/generate.cpp -o "$PRIVATE/generate"
mkdir -p "$PRIVATE/decision"
"$PRIVATE/generate" 8051631 8192 4 > "$PRIVATE/decision/test.csv"
"$PRIVATE/generate" 8052631 16384 4 > "$PRIVATE/decision/generation.csv"
"$PRIVATE/generate" 8053631 8192 4 > "$PRIVATE/decision/value.csv"
python -m experiments.decision_campaign.data "$PRIVATE" "$PRIVATE/decision/test.csv" 8051631 8192 "$PRIVATE/live.json"
python -m experiments.decision_campaign.data "$PRIVATE" "$PRIVATE/decision/generation.csv" 8052631 16384 "$PRIVATE/paired.json" --exclude decision/test.csv "$PRIVATE/live.json"
python -m experiments.decision_campaign.data "$PRIVATE" "$PRIVATE/decision/value.csv" 8053631 8192 "$PRIVATE/value.json" --exclude decision/test.csv "$PRIVATE/live.json" --exclude decision/generation.csv "$PRIVATE/paired.json"
```

Compare the audits to [live](../live_budget/evidence/fresh.json), [paired](../paired_generation/evidence/fresh.json) and [value](../marginal_value/evidence/fresh.json). For Sudoku, use the [prior prefix and exclusions](../dual_retry/REPRODUCE.md). Fetch the next 16 MiB, bytes 234881024 through 251658239 of the [pinned training CSV](https://huggingface.co/datasets/sapientinc/sudoku-extreme/blob/58942f96baeb572ca3127e2a9e9c70f330783d6b/train.csv), as `$STAGING/sudoku-extra.part`. Run `python -m experiments.grid_reader.inputs` with the same five arguments as the dual retry. The output is `fresh.npz`. Only hashes and per-puzzle flags may be published here.

### Isambard layout

Use separate private roots, each containing `jobs`, `src` and `data`. Export `PH_SIF` pointing to the existing PyTorch 25.05 image. Keep SHA-256 input manifests in each data directory as `source.sha256`. Place packages in `src/TAG` where TAG is the manifest stem. Use a single foreground issuer for all roots. Each launch checks the full queue first. The ceiling is five jobs including pending jobs. Every job requests one GPU for less than ten hours.

* **live1** uses the first new CSV as `data/test.csv` and `readers/9682669` plus `readers.sha256` in the root. Run `bash src/live1/queue.sh live1 330 live 9682669 SEED` for 17, 53 and released.
* **value1** uses the third CSV. Add `bank/9673365` with its summary and four archives, then follow the [allocator instructions](../marginal_value/README.md). To run both evaluations sequentially inside one reservation, add the **dualvalue** package and run `bash src/dualvalue/dualvalue.sh value1` once. The frozen value1 implementation stays unchanged.
* **grid1** uses `data/{train.npz,fresh.npz,all_config.yaml,step_16275}`. Run `bash src/grid1/submit.sh grid1`.
* **paircache1**, **pairfit1** and **sequence** share a training root. Include the conditional training and development CSVs and `data/readers/{17,53}_private_9600.pt`. Exclude all test files. Run `bash src/paircache1/queue.sh paircache1 150 cache SEED`. After the first shard, run `bash src/pairfit1/queue.sh pairfit1 30 audit SEED CACHE`. Once both seeds pass and both caches finish, use `bash src/sequence/sequence.sh pairfit1 ARM 17 CACHE17 AUDIT17 53 CACHE53 AUDIT53` for paired, single and none. Each job runs the two seeds in sequence. Every update uses four layouts, four fresh attempts per layout and four same-noise untreated comparison runs.
* **eval1** is an independent root with the second new CSV as `data/test.csv`, the same readers and development data, and no training file. Export `TRAIN_ROOT` pointing to the completed training root. Run `bash src/eval1/evaluate.sh eval1 SEED PART PAIRED SINGLE NONE` for both seeds and parts first and last. The final three arguments are the fit job IDs. This copies only the final checkpoints, manifests and training receipts. The [report](../paired_generation/pg_report.py) uses four independently recorded evaluation shards.

The CLI names in capitals denote substitutions. See [the launch record](RUNS.md) for what has actually run.
