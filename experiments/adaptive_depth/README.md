# Adaptive depth and temporary alternatives

14 December 2026. Read the [notebook](../../docs/parallel_hypotheses/notebook.pdf) for the architecture, trace, controls, costs and decision.

## Results on 12,288 original puzzles

**Close the learned controller at the registered budget.** At the nine-step average ceiling, the fitted heads solved 10,854, 10,861 and 10,868 of 12,288 originals. The mean advantage over four-step serial (10,784) was +0.63 points [0.28, 0.98]. Per-step serial reached 10,833 and reduced the advantage to +0.23 [−0.11, 0.58]. Repeating one trial pair at each new checkpoint solved 10,867 and shuffled offers averaged 10,858. The secondary early-pair policy solved 10,832. Neither registered claim passed. See the [complete paired results](evidence/report.json).

**The informative part is depth.** Stable return at six accepted 9,048, six of them incorrectly. In the [long-run audit](evidence/deep.json) no exact board subsequently reverted at fixed width 64. The parent first solved 481 more between 31 and 126. Of 212 repeated-pair successes missed by the parent through 30, the parent recovered 120 by 126. The other 92 remain distinct through that limit. At the sixteen-step mean ceiling, deep serial round robin solved 11,304 at 15.12 steps on average versus 10,574 with native sixteen. Pushing the most confident survivor first reduced the count to 11,115. An early pair plus round robin reached 11,344. This longer analysis is exploratory. The 126-step audit compares identical billing rules and reports unused work. It was computed from full trajectories.

**Interpretation.** The controller's predicted unedited reward correlated 0.594–0.600 with its target at six. Its predicted paired difference correlated just 0.044–0.046. Validation loss selected iterations 256, 384 and 448. Absolute solvability is much easier to forecast here than which action to take. On the prior assessment, trials shortened some paths and introduced new candidates. There is no internal write from one trial to another. A mechanism that can exploit partial consequences would need a further intervention.

**Deployment.** Live compact execution gave 10,886 for repeated trials versus 10,809 for per-step serial and a learned mean of 10,905.7. Median times per 64 were 384, 514 and 618 ms respectively. Native sixteen took 339 ms. Changing from fixed to live execution flipped 425 individual exact indicators for repetition and 465–490 for the learned variants. These are execution sensitivities, with no change of training data. The [registered decision](PROTOCOL.md) uses width 64.

## Independent higher-budget test

The [additional protocol](REPLICATION.md) and [4,096 new input IDs](replication.json) were frozen at [dec34cb](https://github.com/NiccoGrillo/TinyRecursiveModels/commit/dec34cb9000ec682ce81743e24bfecd6e72e497f). The learned controller was retired. This test compares the fixed repetition policy to strong adaptive serial at mean work capped at 16 and individual work capped at 126. Identical pool size, input, parent score and post-action threshold. The [replication report](evidence/replication-report.json) and [four additional jobs](evidence/replication-jobs.json) are separate from discovery.

**Repeated exploration passed the practical test.** On fixed rows the paired policy solved 3,856 versus 3,745 for per-step adaptive serial. It gained 125 and lost 14, +2.71 points [2.12, 3.37]. It also beat four-step serial by 114 and the single early pair by 94. On actual compact execution, repetition solved 3,848 versus 3,741 (+2.61 points [1.95, 3.32]). Median time on a pool was 1,615 ms versus 1,878 for adaptive serial but 337 for native 16. The native checkpoint solved 3,505. The number of per-puzzle steps and the number of GPU calls are different measures.

**Narrow interpretation.** Repeated guesses at one site beat two different sites by 21 in replay but lost by 12 in compact execution, failing the specificity test. Unrelated digits still beat per-step serial by 61 in replay. In a retrospective check, 105 of 125 replay gains came from a later pair. The unedited path never solved 102 of those 125 through 126. All 14 losses ended before the main track could reach its first exact step. Only 57 wins and no losses versus per-step serial are shared between the two execution modes. No partial consequence is transferred. A separate [single-lane reduction](LANES.md) uses these same inputs to distinguish repeated attempts from the need for simultaneous alternatives.

## A cheaper rival on the same 4,096 originals

The [reduction](LANES.md) was added in [879b265](https://github.com/NiccoGrillo/TinyRecursiveModels/commit/879b2655ccaa8163d2ca0fec239416d4146467d2) after the independent comparison. The [full results](evidence/lane-report.json) reproduce the two-lane run, including saved output indices with a different encoding, per-board correct-cell counts, work, depth and trial counts in both modes. Trying one guess every four main updates yielded 3,819–3,833 exact in replay. Trying one guess every **two** yielded 3,851–3,866 versus 3,856 for simultaneous alternatives. Alternating the rank tied the paired count with 46 gains and 46 losses. Under compaction the dense singles got 3,852–3,866 versus 3,848. In this timing sample the pair took 1,654 ms per pool at the median versus 2,144 ms for dense alternation. Of the 1,107 unresolved puzzles, only the runner-up solved 219 at the funded pair checkpoints. This retrospective opportunity count does not predict whether a single-guess policy can catch up at later states.

**Decision.** Repeated exploration can improve exact accuracy in a controlled full-size checkpoint study. There is no reliable evidence that simultaneous opposing guesses are necessary, nor that the model combines partial deductions. Test equally timed independent restarts and single-lane search before training a model to communicate. These 15 single-GH200 jobs used 5,383 GPU-seconds in total, including the [last four jobs](evidence/lane-jobs.json). At most five jobs ran at once. The notebooks distinguish the two assessment cohorts.

## What was frozen

- The [main protocol](PROTOCOL.md), [extra controls](CONTROLS.md), [predictions](EXPECTATIONS.md) and [input manifest](cohort.json) are at [db7675b](https://github.com/NiccoGrillo/TinyRecursiveModels/commit/db7675bb50c707c8a0895095ccd355260c0bb657). All holdout scoring code is frozen there. Bank creation and fitting used earlier packages with identical relevant source hashes. The additional [long-depth diagnostic](TAIL.md) and analysis were recorded at [d452e77](https://github.com/NiccoGrillo/TinyRecursiveModels/commit/d452e77316c601ca95f53240861c251c1526265f) while evaluation was running and before reading its scores.
- The [prior-art review](prior-art.md) distinguishes early entropy routing, restart policies, guided particles and pooled budgets. Comparisons here use a single released model. The project already records separate FPRM and Maze-Hard checks. A capability ranking against other checkpoints, InfiLoop or flow reasoners would require compatible data, training, stopping and runtime measurements.
- The 12,288 originals are a salted draw from the pinned prefix of a Sudoku source file, disjoint by ID from previous assessment sets, training, calibration and the sealed residual cohort. The selection filters digit-renamed duplicates of questions or solutions against the known forms in [select](../adaptive_clues/feasibility.py). Geometric symmetries and overlap with the public checkpoint's pretraining remain possible. A separate enumerator certifies solutions at data preparation only. This is a new assessment cohort, not official Sudoku-Extreme test performance.

## The decision

[roll.py](roll.py) uses the upstream 512-wide, two-layer MLP TRM in BF16. Each macro calls the shared reasoning module 21 times (42 block calls). The answer uses all eleven output logits. Score a grid by the average winning digit mass over original blanks after StableMax normalization over all classes. After six macros, return parents whose winning digits agree across four and six and whose minimum winning digit mass at six is above .90.

Each 64-board arrival pool may spend 48 more four-macro allocations. Order active parents by current main-path confidence once per round and visit each at most once in that round. Each remaining parent can deepen four steps or try two one-step insertions at the least separated blank. Restore the original input for one more step per copy, then consider the returned candidates. Record every new maximum since six. Exit after a purchase if the best score is at least .98. A trial never advances the parent, and two consecutive trials on the same board are forbidden. Peak work is 30. Returned work stays inside a pool. At the end, deliver one saved whole grid per board.

[fit.py](fit.py) forms two exact-reward targets per eligible undiverted state, averaged over one to three possible horizons. One option spends the first allocation on a trial, the other deepens. The remaining allocations all deepen while active. Train a 40–64–32–2 SiLU MLP on parent features with squared errors for both returns and their difference. Its 4,770 parameters receive AdamW updates (learning rate .002, batch 128, clip norm 1, 512 updates). Select each of three fits by validation loss among eight candidates. Future labels enter targets and calibration only. This is an approximation to future returns. Neither saved trials nor the particular remaining pool budget enters the head. All methods use the same frozen representation and full input.

[The scheduler](schedule.py) includes serial exits every four, two or one steps, a serial priority rule using the mean fitted depth value, one pair at six or ten, repeated pairs at successive checkpoints, and two estimates derived from the same training targets. One averages by depth, the other smooths depth and confidence bins with ten pseudo-observations at the depth mean. The three fitted policies each have controls for shuffling offers at the same depth within a pool, substituting a second site and substituting two digits chosen by a fixed location hash. Unrelated digits sometimes overlap the model's choices. The controls run their own subsequent schedules. Changed exits may affect peers.

[score.py](score.py) first computes potential outcomes at fixed shape, keeping each original in its own row. A no-edit copy must reproduce both states and logits at the first opportunity for every batch and every opportunity for a calibration batch. The wrapper's nine- and sixteen-step correct-cell counts must equal the corresponding replay counts. Normal evaluation always halts at sixteen in [the upstream wrapper](../../models/recursive_reasoning/trm.py). Nine is a controlled truncation. Width 32 keeps the same 64-board allocation pools. Replayed work counts selected steps. Full exploration of every counterfactual costs additional research compute.

[live.py](live.py) executes actual active rows, with the two tentative copies in one batch. Time is synchronized around a whole pool including input and output transfer, parent advance, trial construction, selection, CPU head inference and bookkeeping. The clock excludes label scoring, setup, warm-up, data generation and queuing. Shuffle policy order within each pool. The native wrapper runs in separate timing blocks. Several jobs can share a host. Medians are across pool calls and, for the learned policy, across the three fits. Different batch shapes may change BF16 outcomes. The latency comparison measures this implementation. It does not assert an optimized lower bound.

## How to verify

Replay the published records with NumPy from the repository root. No weights or input grids are needed for analysis. The synthetic tests also import the project dependencies including PyTorch. These commands do no model fitting.

```bash
export PYTHONPATH=.:scripts
python -m pytest -q experiments/adaptive_depth
python -m experiments.adaptive_depth.report
python -m experiments.adaptive_depth.deep
python -m experiments.adaptive_depth.confirm
python -m experiments.adaptive_depth.lane_report
```

[report.py](report.py) verifies the campaign hashes, original IDs, checkpoint provenance and work constraints. Per-original score files are compressed JSON with columns for correct cells, work, main depth, the six-bit trial history and the saved answer's index. Indices 0–24 refer to main steps 6–30. For trial outputs use 25 + five times checkpoint index + lane index. Scores never include full grids. [deep.py](deep.py) re-implements the scheduler from the long track, checks exact agreement of both common 30-cap schedules against the earlier run and computes the late recoveries. The long-track NPZ contains only correct-cell counts, confidence, stop flags and controller estimates. The analysis treats the 192 pools as independent units. Uncertainty uses paired percentile intervals from 10,000 resamples, with fixed training seeds averaged within pool, independent of any post hoc subsets.

## Reproducing model execution on Isambard

All training and new model inference belong on Isambard. See the [earlier storage instructions](../workspace_synthesis/README.md), [source and certification inputs](../conditional_response/README.md), and [checkpoint record](../anchor_revision/README.md). Generate the protected archive in a disposable checkout, confirming the digest and membership against cohort.json.

```bash
export PYTHONPATH=.:scripts
python -m experiments.adaptive_depth.cohort --private "$PRIVATE" --matched "$MATCHED" --enumerator "$ENUMERATOR" --out "$STAGING/test.npz"
```

Export PH_REPO as the checked-out project on scratch, PH_DATA as the absolute root containing ph8-sudoku.npz, ph-synth-13dec/{step_16275,all_config.yaml} and ph-depth-13dec/test.npz, PH_SIF as the PyTorch 25.05 image and PH_OUT as a new private project directory. Keep at most five user jobs outstanding, checking all partitions before each submission. This campaign used caps of 12, 10, 40 and 30 minutes for preparation, fitting, each of four score shards and the long run. Each job gets one GPU. Ask the user before requesting any single job over ten hours.

```bash
submit_depth_study() {
  local jobs
  jobs=$(squeue --me --all -h) || return 1
  test "$(printf '%s\n' "$jobs" | grep -c .)" -lt 5 || return 1
  sbatch --parsable --time="$1" --mem=16G --chdir="$PH_REPO" --output="$PH_OUT/%j.log" \
    "$PH_REPO/experiments/adaptive_depth/$2.slurm" "$3"
}
export PH_BANK=preparation
submit_depth_study 00:12:00 run bank
# After successful preparation use its new Slurm ID.
export PH_BANK="$BANK_JOB_ID"
submit_depth_study 00:10:00 run fit
# After successful fitting use its new Slurm ID.
export PH_BANK="$FIT_JOB_ID"
for shard in 0 1 2 3; do submit_depth_study 00:40:00 run "$shard" || break; done
submit_depth_study 00:30:00 tail tail
```

Keep each job's separate outputs. The [ledger](evidence/cluster.json) maps job-relative path names to analysis inputs and records original source bundles, elapsed allocations and digests. Source bundles included all experiment modules available at submission. The model weights, training bank and certified puzzles remain on the authorized storage. Reproduction requires those inputs. Do not mix a fresh fit with existing score files.

For the 4,096 follow-up originals, use `experiments.adaptive_depth.replicate_data` in the input generation command, set the basename to `replication.npz` and verify against `replication.json`. With the same exports and maximum outstanding queue size, submit shards 0 through 3 with `submit_depth_study 00:28:00 replicate "$shard"`. The post hoc reduction uses `submit_depth_study 00:24:00 lanes "$shard"` after the previous wave completes. The higher-budget outputs use index 0 through 120 for original states. For trial answers subtract 121 and divide by six to find the checkpoint, retaining the remainder as lane ID. A sham has lane index five. In the single-lane reduction the saved index is 121 plus the number of parent updates after six plus the trial rank (zero or one). The fourth column is a trial count in that reduction. All confidence intervals retain entire 64-parent pools and use 10,000 paired resamples at seed 1416.
