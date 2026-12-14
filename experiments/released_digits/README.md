# What two Sudoku trials teach the next one

14 December 2026. **Close this trained chooser.** Trying plausible digits helped because the correct digit was often among them. On fresh histories there was no reliable advantage from learning how to put two trials' responses together. This leaves the [earlier fixed-work search result](../clocked_trials/README.md) intact. The [research notebook](../../docs/parallel_hypotheses/notebook.pdf) gives a worked example, unfavorable instances and the proposed representation change.

## Study 1 · Release all nine alternatives

The [protocol](PROTOCOL.md) was fixed before these runs. Use the [released MLP checkpoint](../anchor_revision/README.md), all original clues, both recurrent states, fixed width 64 and BF16. At the most ambiguous original blank after six macros, try each digit for one step. Restore the unedited puzzle and score after one more step. [Execution](audit.py) also checks identical no-edit states and logits, an ordinary trajectory up to 16, and holding each edit through eight. [Analysis](report.py) averages over the appropriate guesses within each puzzle first.

Of 8,192 new certified originals, 2,285 remained active and 1,791 were still incorrect. Relative to unedited continuation, a wrong top-two guess fixed 3.85 other blanks and spoiled 6.20 on average. Its net effect was −2.35 correct cells [−2.80, −1.89] with 679 gains and 923 losses. Relative to a wrong lower-ranked digit the effect was −2.10 [−2.45, −1.74] with 658 gains and 1,051 losses. Both required positive bounds. The measured effect outside all units shared with the edited cell was −1.67 against continuation. All 494 active correct grids remained correct under both leading releases. The truth, membership of Sudoku units and compatibility with givens are offline diagnostics.

The leading pair solved 391/1,791 under the confidence reader, retaining every correct release available in that pair. The digit ranking advantage over a uniform pair from ranks 3–9 was +4.01 percentage points [2.35, 5.72]. With matching inclusion of the true digit the residual was −2.44 [−3.31, −1.54]. The inclusion term was +6.45 [5.16, 7.80]. These replacement contrasts depend on the specified lower-rank distribution. Continuing through ten under the same four-step ceiling solved 386. The pair gained 186 and lost 181, +0.28 [−1.80, 2.31].

See the [full table](evidence/audit-report.json) and [post hoc witnesses](evidence/witness.json). In 334 of the 391 successes a true leading digit yielded an exact release. In eight only its wrong partner succeeded. In 49 neither leading digit was correct. On three puzzles only the wrong leader solved among nine releases and the ordinary readouts at steps 6–10 and 16. One is `48d6c46ba3b33b7a`. In the opposite example `b4193522efec0ca0` both leaders failed while all seven lower releases solved.

## Study 2 · Train the next decision

The [action design](DESIGN.md) and [fitting rules](LEARNING.md) are bound into the recorded source digests. The [generator](bank.py) computes every next-action outcome from the same unaltered parent and same prior answers. The [chooser](chooser.py) sees only the fields in `KEYS`. Original index selects a deterministic corruption in the crossed diagnostic only. Archive scores, later histories and reference digits are absent from the model input. The [fitting code](fit.py) selects checkpoints on calibration. The [evaluator](evaluate.py) computes actions before looking up the table of outcomes. Every action imposes two private hypotheses for one macro apiece and then releases them for one macro apiece. The same parent continues at four-step intervals. No Sudoku rule is used to choose, read or halt.

- From 49,152 training originals, 7,279, 5,930 and 5,058 decisions were funded at depths 10, 14 and 18. Histories from the same board stay together. The 4,096 calibration originals yielded 620 histories at ten.
- Of 12,288 final originals, 1,820 reached the first opportunity to use earlier trials. Eight already had an exact earlier candidate. All 1,820 enter the primary score. The budget of 1,024 macros per pool of 64 determines eligibility, then each action gets an individual maximum of 4, 12 and 20 further steps. Saved answers are carried forward after retirement. This controlled comparison does not estimate a deployed latency or benchmark solve rate.
- There are four one-site actions numbered 0–3 by ambiguity. Actions 4–15 are aligned then crossed for each lexicographically ordered pair of the four sites. At fixed sites both orientations use exactly the same digits. Each trained model has 621,060 parameters. Seeds 17, 47 and 83 receive identical weight initialization and ordering across the seven conditions within each seed. The TRM backbone is frozen throughout.

The [primary results](evidence/learned-report.json) use the average of three whole-grid exact indicators within each history. Paired 95% intervals resample complete pools of 64 with replacement, average matched seeds inside originals and divide by resampled eligible counts. Each study uses 10,000 draws over 128 and 192 pools respectively with seeds 14127 and 14128. These intervals condition on the trained seeds. No seed is counted as another puzzle.

| Policy | Mean exact | Joint minus policy in percentage points | Paired 95% interval |
|---|---:|---:|---:|
| Joint | 26.78% | | |
| Parent only | 27.18% | −0.40 | [−1.14, 0.33] |
| Leader only | 27.20% | −0.43 | [−1.10, 0.24] |
| Runner only | 26.83% | −0.05 | [−0.69, 0.60] |
| Separate logits | 26.90% | −0.12 | [−0.79, 0.55] |
| Unordered changes | 27.03% | −0.25 | [−0.69, 0.18] |
| Magnitudes | 27.31% | −0.54 | [−1.27, 0.22] |
| Joint with trial identity scrambled across cells | 26.88% | −0.10 | [−0.34, 0.14] |
| Joint with zero messages | 27.25% | −0.48 | [−1.08, 0.10] |
| Original probabilities | 27.22% | −0.44 | [−1.58, 0.74] |
| Learned marginal probabilities | 26.76% | +0.02 | [−1.10, 1.19] |
| Repeat action 0 | 26.01% | +0.77 | [−0.53, 2.08] |

All eleven comparisons failed the positive lower bound. Joint gained/lost 63/82, 102/86 and 67/81 histories against parent, with seed differences of −0.57, +0.27 and −0.92 points. It trailed the magnitude control on every seed. Joint calibration error was lowest at epochs 8/9/8 and worse by epoch 20. The saved training traces include gradient and effective BF16 weight changes plus exact invariance under full exchange of the two views. A comparison based on independent digit probabilities always selects a single site since each two-site product is bounded by the mass at either site and earlier actions win ties. The additive control averages logits, allowing nonlinearities after averaging. The unordered fit discards both within-cell and across-cell association. Scrambling and zeroing at test time may create unfamiliar inputs.

**Forced decisions.** Without earlier exact candidates, compare each orientation to a fair coin over the same two choices, then average the six pairs in each history. Joint gained +0.034 points [−0.225, 0.292] over the coin. It led parent by +0.221 [0.046, 0.395], yet trailed separate scores by 0.080 [−0.273, 0.115] and was +0.003 [−0.054, 0.061] against scrambled identity. The preregistered interpretation required a positive lower bound against both parent and separate scores as well as a positive overall result. For the zero-inclusion subgroup, joint led separate scores by +0.202 [0.055, 0.374] and parent by +0.042 [−0.212, 0.271]. Only 41 of 1,401 such pairs had distinct returns. Subgroup intervals are descriptive without multiplicity adjustment.

**Review after evaluation.** [Selection analysis](selection.py) uses the frozen choices and [preserves all fixed-action contrasts and examples](evidence/selection.json). On 2,001 of 10,872 pairs the orientations had different values. Joint made 2,999 better choices and 3,004 worse choices across seeds. Perfect orientation was worth 6.73 points over a coin. Of that opportunity 5.38 points arose where both lists contained truth. Scrambling preserved 31,849 of 32,616 forced choices and 5,076 of 5,460 actual actions. On rows where joint chose two sites without prior success, both lists contained truth on 2,511/5,355 vs 42.12% in expectation under uniform sites on those rows. This +4.77 point advantage [3.33, 6.26] evaporated against parent on 5,344 matched two-site decisions, 2,504 vs 2,505. The inclusion bits do not identify which digit is correct.

The confidence archive immediately retained 4,009 of 4,010 available exact releases on histories with no earlier exact candidate. All three seeds missed an immediate solution on 648 of the 1,083 histories with one available. Among actions releasing no correct grid, only index 11594 in that subset showed any difference later. Index 10944 was an additional exception with a prior exact candidate. No action had a decrease over recorded horizons. This is almost entirely a decision about immediate solutions. The protected parent has no route to carry forward partial progress from the chosen action except through which complete answer is saved and whether computation stops.

**Reporting correction.** The immutable evaluator interleaves immediate-only decisions for joint, crossed and zero within each seed in `joint_early`. [The reporter](policy_report.py) separates those nine records by stride three, with a [regression test](test_policy_report.py). This concerns only a diagnostic. The primary three-horizon decisions and forced choices already have distinct keys. No checkpoint was selected or refitted on test. The fixed-action range was 25.40–27.45%. The immediate-only head scored 27.55%, compared with 27.67% when its messages were zeroed. These observations cannot select a new policy on these puzzles.

**Training-only check for the next design.** [The proposed label](target.py) indicates aligned, crossed or neither according to which orientation can supply both correct digits in a single copy. On 43,344 site pairs from 7,224 depth-ten training histories without prior success, the label was aligned 9,340 times, crossed 9,342 times and neither for the rest. With both digits available the true orientation beat the other on 6,063, lost on 466 and tied on 12,153. Following the true pairing where available and flipping a coin elsewhere would gain 4.79 points over random orientation across all pairs. The return oracle gains 6.79. Neither is deployable. Using the sign of the trial-to-trial difference of each site's current top-two margin gives +0.24 points, compared with −0.07 using the last two parent snapshots. These are exploratory training numbers. [The training aggregates](evidence/target.json) report depths separately with signed units equal to six times the sum of gains over the coin. To regenerate on Isambard, run `OPENBLAS_NUM_THREADS=1 python3 experiments/released_digits/target.py "$ORIGINAL_PH_OUT" 9399323 9399324 9399325 9399326` using the private output root in the training ledger. Only training data are opened. No new model execution is involved.

**Next decision.** [A feature collision](test_identity.py) shows that exchanging two symbol identities throughout one non-query cell's history can leave the entire input bitwise unchanged. This demonstrates a limitation of the encoding on synthetic tensors. Its relevance to real failures is open. The next design should preserve symbol correspondence, predict both-site assignments directly, and earn its place by improving actual returns over independent choices on new originals.

## Reproduce the reports

Run at repository root with NumPy. Tests also use the project dependencies including PyTorch on synthetic tensors. No model or puzzle file is required for these checks.

```bash
export PYTHONPATH=.:scripts OMP_NUM_THREADS=2
python -m pytest -q experiments/released_digits experiments/clocked_trials experiments/adaptive_depth
python -m experiments.released_digits.report
python -m experiments.released_digits.witness
python -m experiments.released_digits.policy_report
python -m experiments.released_digits.selection
python -m experiments.released_digits.plots
```

[Audit records](evidence/audit-cluster.json) use ordinary readouts at 6, 7, 8, 9, 10, 16, then nine released and nine held guesses in rank order. The [evaluation ledger](evidence/eval-cluster.json) identifies the compressed arrays. Indices address the test part of [the membership file](ids.json.gz). Rows preserve prior exact flags, shortlist inclusion, immediate coverage and all sixteen three-horizon return vectors, plus chosen actions and forced orientations by fitted seed. The analysis verifies membership and execution digests. Checkpoints, original grids, complete solutions and private feature tables remain outside Git.

## Recover or regenerate the runs

The [manifest](cohort.json) covers a new segment of the [pinned Sudoku-Extreme training CSV](https://huggingface.co/datasets/sapientinc/sudoku-extreme/resolve/58942f96baeb572ca3127e2a9e9c70f330783d6b/train.csv). Stage its initial 33,554,432 bytes as `$STAGING/train.part`. The [builder](cohort.py) verifies the new and earlier prefix hashes, excludes all complete records in the first 8 MiB, checks known earlier memberships and removes repeated digit-canonical forms where available. It uses [the existing certification and exclusion inputs](../conditional_response/README.md) and [matched training archive](../adaptive_depth/README.md). Only holdout IDs are used for exclusions. The 896 boards stay sealed. No guarantee covers all geometric symmetries or undocumented public pretraining overlap. Exclude these 73,728 originals in future evaluations.

Use a disposable checkout for regeneration as the builder writes the manifest and ID list there. Compare against the committed digests before staging.

```bash
export PYTHONPATH=.:scripts
python -m experiments.released_digits.cohort --private "$PRIVATE" --matched "$MATCHED" \
  --enumerator "$ENUMERATOR" --out "$STAGING"
git diff --exit-code -- experiments/released_digits/cohort.json experiments/released_digits/ids.json.gz
```

For GPU work use Isambard via `u6aag.aip2.isambard`. Set and export absolute `PH_REPO` for the scratch checkout, `PH_OUT` for a new empty private directory, `PH_SIF` for the PyTorch 25.05 image and `PH_DATA` for the protected data root. This contains `ph8-sudoku.npz`, `ph-synth-13dec/{step_16275,all_config.yaml}` and `ph-nine-14dec/{audit,train,cal,test}.npz`. Use a separate wave for each line group below. Verify successful Slurm status and recorded hashes of each wave before starting the next. Set comma-separated job IDs from the new run in ascending shard order. Keep no more than five outstanding jobs across the account and seek approval for a job exceeding ten hours.

```bash
submit_digit_study() {
  local jobs
  jobs="$(squeue --me --all -r -h)" || return 1
  test "$(printf '%s\n' "$jobs" | grep -c .)" -lt 5 || return 1
  sbatch --mem=16G --parsable --chdir="$PH_REPO" --output="$PH_OUT/%j.log" \
    "$PH_REPO/experiments/released_digits/$1.slurm" "$2"
}
# Audit
for shard in 0 1 2 3; do submit_digit_study run "$shard" || break; done
# Training and calibration tables
export NINE_TEST=0
for shard in 0 1 2 3; do submit_digit_study bank "$shard" || break; done
# Fit seven models per seed after recording the four bank job IDs
export NINE_BANKS="${TRAIN_JOB_IDS:?}"
for shard in 0 1 2; do submit_digit_study fit "$shard" || break; done
# Held-out table
export NINE_TEST=1
submit_digit_study bank 0
# Test frozen checkpoints after recording all three fit IDs and the test job ID
export NINE_FITS="${FIT_JOB_IDS:?}" NINE_BANKS="${TEST_JOB_ID:?}"
submit_digit_study evaluate 0
```

Each ledger records the private root, previous repository revision, source package digests, raw filename mapping, individual allocations and transfer hashes. Each output directory is named by job ID. The fit jobs retain the seven selected checkpoints as `<arm>.pt` next to `fit.json` with their SHA-256 values. A new measurement needs its own ledger. Preserve the originals.

| Stage | Isambard jobs | GPU-seconds |
|---|---|---:|
| [Nine-digit intervention](evidence/audit-cluster.json) | 9399209–9399212 | 373 |
| [Train and calibration tables](evidence/bank-cluster.json) | 9399323–9399326 | 1,445 |
| [Fitting](evidence/fit-cluster.json) | 9411966–9411968 | 481 |
| [Separate test table](evidence/testbank-cluster.json) | 9411970 | 239 |
| [Frozen predictions](evidence/eval-cluster.json) | 9412171 | 71 |

One NVIDIA GH200 120 GB per job, PyTorch 2.8.0a0+5228986c39.nv25.05, 2,609 allocated GPU-seconds (0.725 GPU-hours), peak four jobs, longest 369 seconds, maximum requested wall time 45 minutes. All completed with exit 0:0. Peak allocated tensor memory 1.90 GiB. The audit used 45 recurrent steps per original including two parity steps, plus separate warm-up and validation. The learning tables used 3,701,376 / 181,248 / 540,928 recurrent steps on train / calibration / test including padding. Training consumed 270.2 seconds inside the fit routines in total. Reading the cached 1,820 histories took 14.3 ms for the joint model at the median across seeds. Live execution with a new schedule was conditional on crossing the decision thresholds and was not run.
