# Can cross-site trajectory information create a better next state?

Full-input Sudoku study on Isambard, 13 December 2026. The [prospective protocol](PROTOCOL.md) specifies the frozen public model and four separately trained versions of the learned workspace update. The [training code](train.py) differentiates through two full macros on a GH200. All shared original weights stay fixed. A separate [numerical audit](REPLAY.md) addresses discrepancies between evaluating regrouped states and running the selected checkpoint from input to output.

## Final decision after replication

**Close this writer at the tested budget.** The [numerical audit](evidence/audit.json) reproduced the cached seed-17 counts exactly. Compact live execution changed 97 count values, including 11 gains and eight losses of exact solutions. Using the active width of each original batch throughout the continuation restored every live count, matched the fork states exactly and reconciled the no-write and ordinary parent controls. The paired minus crossed difference changed from −0.07 points to +0.55 (+0.07 to +1.07) in that audit. Re-evaluation used the same puzzles. This sensitivity motivated a [separate locked replication](CONFIRMATION.md).

The replication ran the three frozen bound and three frozen unordered checkpoints on [4,096 disjoint originals](confirmation.json). The [report](evidence/confirmation-report.json) checks four archived blocks against the membership sequence and all six weight digests. The main effect failed. Live bound solved 3,575 / 3,569 / 3,583 and crossed solved 3,573 / 3,575 / 3,579. The mean advantage was zero (95% paired interval −0.220 to +0.220 points). Regrouping active states gave −0.065 points (−0.277 to +0.155). Live vs regrouped, 70, 56 and 61 exact indicators for the three proposed fits changed. This experiment diagnoses sensitivity to numerical execution and does not isolate a particular kernel.

The live-width equal split solved 3,579 vs serial 3,552. Its 99 gains and 72 losses give +0.66 points (nominal 95% paired interval +0.02 to +1.29, two-sided exact discordant-pair p = .0465). This contrast is descriptive and unadjusted for multiple comparisons. The parallel split and full-width serial variants reached 3,578 and 3,551. Hybrid shape comparisons can cross the conventional threshold. The same 27-board advantage in these two matched configurations is preliminary. No robust learned advantage emerged. The learned proposal trailed the equal split by 0.08 points on average (−0.46 to +0.28).

Three groups explain the equal split. Among 3,018 common exits at six there was one error. On the 447 remaining boards where a branch had an exact answer at eight, split vs serial gave 447 vs 388. On the other 631 it gave 115 vs 147, with 40 gains and 72 losses. The latter groups use labels after execution. They cannot choose who should branch at deployment. The practical question is how much early coverage survives after a strong serial baseline also reuses saved compute.

## What was measured

In the locked comparison the three bound fits solved 880, 878 and 884 of 1,024 fresh boards. Adaptive serial reached 880 and fixed equal division 888. Bound minus serial averaged +0.065 percentage points, 95% parent bootstrap −0.944 to +1.042. The comparison missed the two-point criterion. Crossing half the site identities changed all 292 active messages per fit before casting. It gave 883, 877 and 884 solves. The average change in the intended direction was −0.065 points. All 732 early returns were exact in this cohort. Of 174 with no exact candidate at eight, the three writers solved 30, 28 and 34. Equal division and serial each solved 38, sharing 24. Across the other 118 active inputs with an exact answer available, the equal split recovered 118 and serial 110.

A site-wise unordered architecture has no way to detect which remote observations travel together. The bound writer uses a local signed gap times a mean signed gap from all other blanks. The local gap is 64 dimensional. A simultaneous lane exchange negates both factors and leaves the message unchanged. Crossing only a subset can change the relative sign while preserving every per-site unordered pair. This distinguishes available information. The learning objective allows a policy to ignore that information.

The reader saves the candidate with highest mean maximum digit probability on the original blanks. Its comparisons include every initial candidate and every continuation macro, with earlier answers winning ties. The three independent lane oracle gets access to the labels at every step solely for attribution. A correct answer could be present yet missed by confidence selection.

- [Campaign ledger and checksums](evidence/cluster.json), [bank membership digests](evidence/bank.json), [aggregate comparison](evidence/report.json), [live timing](evidence/clock.json), [batch-shape audit](evidence/audit.json).
- [Proposed model](evidence/bound/result.json.gz), [unordered control](evidence/unordered/result.json.gz), [single alternative](evidence/single/result.json.gz), [prior parent](evidence/history/result.json.gz). Each directory includes calibration curves, selected steps, gradients, measured post-cast writes and checkpoint digests.
- The initial 512 [response experiment](../conditional_response/README.md) and 1,024 [allocation experiment](../continuation_value/README.md) explain the two rejected approaches. The three populations are disjoint by original ID. Public pretraining overlap remains unknown. No comparisons here are official leaderboard metrics.

The only inference differences between writers are inputs to the same-sized update. Calibration selected the no-write initialization for all history seeds, one unordered and one single fit. At the registered endpoint, choosing no write can beat a trained model. Controllers that used only the parent still retained all three step-eight candidates, so this is a mechanism control. Serial receives the unbranched active budget of 18 macros. No symbolic constraints, solver hints or validation checks are part of inference.

## Reproduction and safeguards

Only run fitting on **Isambard**, never on a workstation. Limit outstanding jobs to five and obtain the user's approval for any job over ten hours. Project access, Slurm, an existing apptainer image, the original private cohorts and the public [checkpoint](../anchor_revision/README.md) are required. The experiment files record all hashes. The registered input generator uses the [same private storage and certifier](../conditional_response/README.md) with a new exclusion manifest and salt. Set the private variables in a disposable checkout, then generate the protected archive.

```bash
export PYTHONPATH=.:scripts
python -m experiments.workspace_synthesis.cohort --private "$PRIVATE" --matched "$MATCHED" --enumerator "$ENUMERATOR" --out "$STAGING/fresh.npz"
```

On Isambard, PH_REPO points at the exact repository revision in scratch. PH_DATA contains ph8-sudoku.npz and a private ph-synth-13dec directory holding step_16275, all_config.yaml and fresh.npz. PH_OUT is an empty per-campaign directory under the project and PH_SIF is the absolute PyTorch 25.05 SIF path. The launch scripts expect these variables exported. The campaign used one GPU per job. Check the live queue before each wave and use the fresh job IDs, never the existing output roots.

```bash
export PH_BANK=preparation
script="$PH_REPO/experiments/workspace_synthesis"
squeue --me --all
sbatch --parsable --time=00:30:00 --chdir="$PH_REPO" --output="$PH_OUT/%j.log" "$script/run.slurm" bank
```

After successful bank completion, set PH_BANK to that job ID. Launch the next wave only when the four slots are available.

```bash
export PH_BANK="$BANK_JOB_ID"
test -f "$PH_OUT/$PH_BANK/bank.json" || exit 1
squeue --me --all
for arm in bound unordered single history
do
  sbatch --parsable --chdir="$PH_REPO" --output="$PH_OUT/%j.log" "$script/run.slurm" "$arm"
done
```

The timing script takes the bound job ID after seed 17 is saved. The independent re-evaluation takes all four completed job IDs in order, joined by hyphens. Neither fits models.

```bash
sbatch --parsable --chdir="$PH_REPO" --output="$PH_OUT/%j.log" "$script/clock.slurm" "$BOUND"
sbatch --parsable --chdir="$PH_REPO" --output="$PH_OUT/%j.log" "$script/replay.slurm" "$BOUND-$UNORDERED-$SINGLE-$HISTORY"
```

To audit the checked-in evidence without a GPU, run the following from the repository root. These commands do no optimization and need no raw puzzles. The first uses regrouped carries. The second uses the same active width throughout each batch and retains the original replay differences.

```bash
export PYTHONPATH=.:scripts
python -m experiments.workspace_synthesis.analyze
python -m experiments.workspace_synthesis.audit
python -m pytest -q experiments/workspace_synthesis
```

The two fit-only training strata use labels only to sample the data. The shared states, inputs, validation choices and calibrated weights are isolated from the final labels. The frozen bank contains private grids and has deliberately been excluded from Git. The model timing uses 16 synchronized calibration measurements of batch size 32 per policy after warm-up. It includes CPU transfers in the actual policy implementations. The equal-split comparison refers to measured parallel execution. Re-evaluating the three lanes separately for matching numerical shape changes timing, so those timings are not assigned to the audit.

## Replication commands

The confirmation cohort uses the same private inputs and also excludes all GPU study originals. In the generation command above substitute `experiments.workspace_synthesis.confirm_cohort` and write `confirm.npz` beside `fresh.npz`. The released scripts are frozen against the recorded IDs. For a new campaign, retain the original filenames in an isolated output directory or substitute the two checkpoint directories in confirm.py before freezing the new code digest. Keep the four confirmation jobs separate from the training wave.

```bash
squeue --me --all
for shard in 0 1 2 3
do
  sbatch --parsable --chdir="$PH_REPO" --output="$PH_OUT/%j.log" "$script/confirm.slurm" "$shard"
done
```

To audit the published confirmation from the four compressed ledgers without training or data access, use `PYTHONPATH=.:scripts python -m experiments.workspace_synthesis.confirmation_report`. Read the member hashes in evidence/cluster.json. The block outputs contain no board grids. The source tarballs, private caches and model weights are retained under the recorded Isambard campaign and staging paths. All eleven jobs finished, including the independent calibration timing, shape check and four confirmation blocks. Peak simultaneous jobs were five. Total use was 1,510 GH200 seconds (0.4194 GPU-hours). There is no outstanding job.
