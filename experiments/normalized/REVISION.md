# Can an attempt use evidence that belongs together?

**Untrained prototype.** Keep this experiment separate from the [standardized solver and reader comparison](../robustness/NORMALIZED.md). First establish the solver and freeze a strong candidate-local reader. The question here is whether retaining the identity of an entire attempt helps a network produce a new correct answer when every original candidate failed.

## Why revisit revision?

| Previous experiment | What limits the conclusion |
| --- | --- |
| [Longer reader fits](../history_control/OUTCOMES.md) on 16,384 fresh mazes | The full-depth individual reader reached 98.471% strict accuracy and the linked reader reached 98.472%. A better choice from the same grids can explain much of the earlier improvement. |
| [Eight thousand editor updates](../answer_revision/OUTCOMES.md) on another 16,384 mazes | Four anchors each edited their own answer. A random peer supplied a preferred alternative at disagreements. The paired editor lost 0.153 percentage points against private revision. A displaced peer hurting the trained model did not establish a benefit from genuine peers. |
| [Sixteen thousand updates](../revision_budget/OUTCOMES.md) on a separate cohort | Both editors returned 98.471% strict accuracy and each rescued 335 of 833 original failures across two solver fits. The learning schedule mattered. A direct copying route remained unproven. |
| [Sudoku workspace replication](../workspace_synthesis/README.md) | Binding a local disagreement to a remote summary failed to beat the fixed split convincingly. Changing execution width also changed outcomes. Keep solver predictions bitwise fixed across comparisons. |

The old Maze editor used verified routes and training targets assembled from solver outputs. Its absolute score belongs to that data and supervision regime. The standardized proposal below would use only the supplied training references.

## What changes in the architecture?

Suppose three attempts disagree near one position. In two attempts, the same proposed symbol may come with different predictions elsewhere. A frequency table at that position cannot tell which remote predictions came with which choice. The [prototype](revision.py) gives each attempt a small set of learned summaries of its own positions. An editor can retrieve the summary that fits its current question about a symbol. Its retrieved evidence can change a whole collection of output symbols. There is no prescribed target cell, peer, edit operation or route checker.

1. For each attempt, position and symbol, encode the probability history at the supplied normalized times. Include change from the last reading, input-token equality, final probability and generic coordinate features. The same weights operate on all symbols and attempts.
2. Write four vectors per attempt and symbol. Each vector is a weighted sum over positions, with weights learned from that attempt's evidence and normalized over positions. A vector never mixes donors during this write in the linked version.
3. Start one private revision from the last prediction of each attempt. At each position and symbol, query the set of permitted vectors for that symbol. Mix the retrieved vector with the anchor's own evidence, state and a mean across symbols. Predict a residual to the symbol's log probability. Repeat twice with tied weights and fixed evidence. This permits edits even where no peer proposed the winning symbol. No revision overwrites a solver state or another revision.
4. Save the original candidates and append one hard revised grid per attempt. An independently trained, frozen reader scores each grid from the input, that grid and its normalized clock. It sees neither the revision origin nor another grid, donor features, confidence or energy. Apply the same predeclared duplicate and tie policy to every arm after scoring.

The default editor has 13,252 parameters. The residual head starts at zero over a 95% final prediction and 5% uniform mixture. This makes unproposed symbols reachable. Check initial argmax parity on the actual records, since numerical ties can shift. If two symbols are indistinguishable throughout the full input and proposals, equivariance forces equal scores. This limitation particularly affects hard predictions.

### Information controls

| Mode | Evidence entering a revision | Interpretation |
| --- | --- | --- |
| `private` | Only vectors written by its own attempt. Other attempts are masked before the attention softmax. | Measures how far an equally parameterized learned repair can go alone. |
| `marginal` | Average the encoded local histories over attempts **before** writing spatial summaries. Keep the private query unchanged. | Preserves a learned summary of the distribution at each position. Removes donor identity across positions. |
| `linked` | All attempt-specific vectors, including the anchor's, as an unordered set. | Tests retrieval from coherent proposals. |
| `swap` | Reassign whole local histories by an independent attempt permutation at each position before writing the vectors. Preserve each private anchor. | Scrambles which positions went together while preserving every per-position multiset. One common permutation at all positions must leave predictions unchanged. |

Train the first three arms independently with identical initial weights, records, draws and optimization. Use the same parameter shapes and dense computations. Time each because masks, activation traffic and kernels can change runtime. Also evaluate the linked weights under swaps. A drop after swaps alone can reflect a distribution shift. If that drop motivates a stronger mechanism claim, train a fourth matched arm with swaps throughout. Store the maps independently of answers. A private score or revision cannot depend on another attempt even when one puzzle is copied into different batches.

## Proposal interface

`Proposals` takes the original input tokens with shape `[B,L]`, probabilities `[B,K,T,L,V]` and a shared clock `[T]`. Here B counts puzzles, K attempts, T ordered readings, L positions and V aligned symbols. A time is the fraction of a fixed solver horizon already spent. An editor inherits its anchor's final clock. Account for editor work separately. The clock describes progress within a run. It gives no cost equivalence between a TRM macro update, an EBR descent and an FPRM iteration.

For the first comparison use decoded grids for **all** solvers. For a separate probability-rich comparison use each solver's native, normalized categorical readout evaluated in float32. Never softmax an energy or silently exchange probabilities for scores. Map all input and output symbols to the same vocabulary and undo any spatial and symbol transformations before constructing the batch. Freeze the time grid and synchronize attempts. For genuinely different observation schedules, use separate panels. Identical deterministic starts are a null control.

```python
from experiments.normalized.revision import Proposals, Revision, candidates

# Hard solver outputs in the original coordinates. All tensors share a device.
batch = Proposals.from_ids(tokens, grids, time, vocab)
editor = Revision().to(tokens.device).eval()
revised = editor(batch, mode="linked", layout=(height, width))
archive = candidates(batch, revised)
scores = archive.scores(frozen_reader)
```

The example shows the interface at initialization. A reader callable receives flattened batches of single inputs, grids and scalar times. It must score each example independently in evaluation mode. The code returns scores and leaves selection to the experiment. Inputs use no padding across positions. Simultaneous relabeling of aligned input and output categories permutes the editor's logits. Ordering the attempts differently permutes the revisions. Hard decoding ties and a reader's tie policy need their own audit.

## How to falsify the idea

1. **Check there is an opportunity to generate.** On training data only, count distinct layouts without an exact answer in the original bank and measure disagreement on those layouts. If nearly all original sets already contain a correct grid, use a separately declared earlier horizon or stop this study. Memory cannot prove generation through a different ranking of already correct grids.
2. **Freeze the proposed test before fitting.** Start with the standardized Maze-Hard training source, paired solver seeds and a fixed horizon. Retain the same original grids in every arm. Use only reference supervision, with the same layout sampling, loss and budget for all editors. One starting loss is per-position negative log probability of the supplied answer, averaged within each anchor and layout. Predeclare how to handle easy layouts and report training exposure, collection, training and selector costs. The possible overemphasis on one arbitrary shortest path is a limitation of this loss.
3. **Measure generation before selection.** On every puzzle record whether any original exactly matches the target and whether adding revisions creates an exact answer. The primary proposed quantity is the fraction of *all* layouts rescued from an empty original bank. The denominator stays fixed across methods. Also show the fraction among original failures, unique new grids, missed available answers, selected accuracy, harms and route validity. Increased availability without better returned answers supports a generation result only.
4. **Require both mechanism controls.** Pair linked against private and marginal under equal work, with repeated seeds kept together per layout. Before evaluation choose sample size from training-only discordance estimates, specify simultaneous intervals and freeze the deployment criterion. If either contrast lacks a positive lower bound, leave the claim of beneficial binding unsupported. If linked beats private alone, local aggregation may suffice. If the private editor wins, keep it as the deployment baseline. Compare to spending the measured extra time on solver depth or independent proposals.
5. **Check transfer without moving the target.** Separate refitting on TRM, EBR and FPRM outputs from using the same fitted weights unchanged. Report the previously examined public test and fresh disjoint layouts separately. A Sudoku result needs its own evaluation. Neither task's success alone establishes solver-independent improvement.

Synthetic CPU checks use `python -m pytest -q experiments/normalized/test_revision.py`. They activate a nonzero probe head without fitting weights, check gradients and finite changes across inputs, and test that changing the connections can affect results even with unchanged local evidence. These are implementation checks. No quality, speed or generalization gain has been measured.
