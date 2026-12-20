# Does an EBR-trained reader transfer to FPRM without refitting?

**Protocol fixed before scoring any new predictions.** The hypothesis is that a
reader trained on outcomes of one solver family recognizes good proposals from
a different frozen solver. Keep the task, generator, alphabet and output size
fixed. This study tests a change of solver under a specified inference budget.
It cannot establish cross-task transfer, official Maze-Hard performance or a
benefit from exchanging information during generation.

## Inputs and fits

Use [8,192 new generated layouts](evidence/fresh.json), seed 8055631, after
excluding 234,520 earlier wall patterns up to square symmetries. All admit
multiple shortest paths. Keep the given order and both contiguous halves of
4,096. Use the first 64 rows from the older development file only for a
technical preflight. Do not select any parameter or stop on accuracy.
Preflight never receives the new file or reads a development answer.

Use all four final no_energy exponential averages from the
[EBR selector study](../reader_challenge/PLAN.md), job 9712073, seeds
17, 53, 79 and 107, step 9,600. Each acts independently. No fitting,
normalization adjustment, FPRM-derived energy or tuning on the target solver.
The training clock indicator stays at its first value (EBR step 42) at both
FPRM horizons. Each reader sees one proposed grid at a time, in original
coordinates, with the original input. Use the training code's eight-way
decision, keeping the first duplicate. Report the independently trained
neither and counts arms as diagnostics. The former omits both explicit
counts and energy but may count through its learned features. The latter
uses only explicit count changes and the fixed clock.

## Generation

Use the [released Maze EMA](https://huggingface.co/fixed-point-reasoners/fprm),
step_78120, with the [native FPRM implementation](https://github.com/nilskiKonjIzDunava/fprm/blob/main/models/fixed_point_reasoning/fprm.py).
The local source hashes fix the release. As in the
[previous trace](../anchor_revision/maze_trace.py), instantiate the current
FixedPointReasoningModel_ACTV1 class from the checkpoint YAML and require an
exact state-dict match after removing the training wrapper prefix. The YAML
names an older class. Override the raw checkpoint settings using the release's
evaluation values, 35,000 maximum iterations, decay 0.996, patience 10,
residual tolerance 0.1. Use eval mode, native BF16 state and CUDA BF16
autocast. At evaluation one call takes one fixed-point update.

Evaluate only a prefix. **Primary horizon 400, secondary 100** follows our
[prior trajectory protocol](../anchor_revision/maze_protocol.md), with
one group of eight grids per horizon. The late selector cannot consult
the earlier grids. The release's long-run number is not comparable to this
shorter generated-data test.

For each consecutive batch of 16 layouts, apply identity and rotations by
90, 180 and 270 degrees counterclockwise, then a left-right flip followed
by those same four rotations. Flatten layout first, view second. Run the
128 sequences in a single native batch. Seed with 21310000 plus the
zero-based **global** batch index (preflight uses 21210000 plus index).
The native nonfixed initializer draws independent truncated normal entries
for every sequence. No added inference noise, dropout or manual hidden-state
changes. Views share the native batch stop, not the initial latent.
The native code halts the entire batch if the maximum residual across
sequences falls below 0.1 or the maximum step size falls below 0.001.
Respect the first such stop. Keep that output for any later requested
horizon. Never reset a halted batch or apply a per-example substitute.
Report actual steps and halts separately. Maximum work at 400 is 3,200
native updates per layout. Different kernels, batch sizes and devices can
change trajectories.

## Selection

Invert each view on the logits. Take the unmodified highest-logit token
at each site, including walls and endpoints. All selectors must choose
one of those eight intact strings. No repair, rule, projection or label
is available to a selector. Use original input spaces for confidence
averages. Compute probabilities in float64 using all six logits and the
[released StableMax formula](https://github.com/nilskiKonjIzDunava/fprm/blob/main/models/losses.py).
The following deterministic controls use exactly the same proposals.

| Control | Criterion to maximize |
|---|---|
| mean | Mean of per-cell maximum probabilities on input spaces |
| logmean | Mean log maximum probability on those cells |
| weakest | Lowest maximum probability on those cells |
| q | Native Q halt logit, trained on whole-sequence correctness |
| residual | Negative native fixed-point residual |
| mode | Number of identical whole-grid occurrences |
| medoid | Negative sum of whole-grid Hamming distances to the eight grids |
| consensus | Mean log probability of the proposal's symbols under the arithmetic mixture of all eight aligned distributions on input spaces |

Break ties among controls by mean confidence and then earlier view. Use
first occurrence on reader ties, as in training. Record the identity-view
output separately. Q is a native prediction of exact success, exposed as
a comparator. [FPRM's Maze evaluation](https://arxiv.org/pdf/2606.18206#page=26)
uses exact accuracy, and the inference halt itself uses fixed-point
diagnostics. These eight-view rankings are additional tests.

## Decisions and uncertainty

After each half's grids and choices have been saved and hashed, apply the
same [EBR grading wrapper](../prefix_memory/metrics.py) as in study 1.
Primary success requires any shortest path with only blank-to-path edits.
Record exact reference match, shortest-path flags, availability, unique
grids, mixed groups, overlooked successes, and reader gains and losses.
The scoring unit is a layout. Count repeated controls once per layout.
Average the four paired differences within layout. Resample 512 complete
batches of 16 jointly for the reader and comparator (20,000 percentile
bootstrap draws, seed 27611) because halting is shared within a batch.

At 400, require a positive lower two-sided 95% limit for no_energy
against **every** listed deterministic control and a positive point
estimate for each reader seed against each control. This is a joint claim,
requiring all contrasts, with no selection of the weakest baseline.
An unestimable interval cannot pass. Report each comparison, even if the
joint criterion fails. Identity, 100-step, exact, neither and counts
results are descriptive. A separate attribution to spatial features
would require beating counts. The experiment conditions on these fixed
fits, one FPRM checkpoint, the ordered stream and generated layouts.
Report generation and selection costs separately. No speed claim follows
from equal generator work.

## Run and audit

Stage transfer.py, controls.py, PLAN.md, the unchanged reader_challenge
challengers.py, answer_archive reader.py and budget.py, and prefix_memory
metrics.py flat in the launcher directory. Preserve EBR evaluators/maze_path.py,
dataset/common.py and their empty package initializers. NATIVE contains
the FPRM models tree, all_config.yaml and step_78120. FIT is the EBR fit
directory containing done.json, config.json and the 12 required EMA files.
RUN is a new job-specific directory ending in the Slurm ID. Each GPU command
uses one GH200.

```bash
python -u transfer.py preflight RUN NATIVE FIT DEVCSV
python -u transfer.py evaluate RUN NATIVE FIT TESTCSV FRESHJSON PREFLIGHT_DIR HALF
```

Preflight replays a complete batch at fixed seed, checks the decisions
against an energy-placeholder perturbation, and times the unchanged
400-step budget on development inputs. Check the estimated per-half time
before submitting HALF 0 and HALF 1. Both halves verify the preflight
receipt, inputs, source, fit and native hashes. Do not choose a horizon
from either half's outcomes. Preserve private.npz and selections.npz for
audit. For a combined CPU report, retain score.json and groups.npz for
both halves and the preflight.json receipt from preflight.

```bash
python -m experiments.family_transfer.report PREFLIGHT_DIR HALF0_DIR HALF1_DIR --out RESULT
```
