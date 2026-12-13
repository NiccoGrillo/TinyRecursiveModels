# Which unfinished Sudoku computation should continue?

**The learned allocator failed the prospective test.** Fourteen puzzles missed by serial reasoning were already solved by a tentative branch before the allocator acted. When all three early attempts were wrong, serial reasoning solved more puzzles than any joint fit. The most promising follow-up is to test whether cheap probes improve the trade-off between work and exact solves against an equally adaptive serial solver.

[Protocol](PROTOCOL.md) · [Additional controls](REVIEW.md) · [Locked files](locked.sha256) · [Fits](fit.json) · [Paired results](summary.json) · [Parent ledger](ledger.json.gz) · [Post hoc replay](decomposition.json)

## What ran

The frozen public Sudoku TRM saw all clues. We used 4,096 training and 256 calibration puzzles and [1,024 separate test puzzles](cohort.json), excluding the preceding 512. The 896 reserved cases stayed sealed. A separate enumerator checked the target solutions. Overlap with public pretraining is unknown. A solve requires all 81 predictions to match the reference.

1. Run six backbone macros. Return the answer if every blank has the same winning digit at four and six and each winning digit probability exceeds 0.90 at six. All 742 exits were exact here. The other 282 puzzles stay active.
2. Select the blank with the smallest top-two margin. Copy the full state into three lanes. Lane 0 continues normally. Lanes 1 and 2 provisionally fill that blank with the leading and second digits respectively for one macro. All three take another macro on the original input. Save the most confident grid at eight. Confidence averages the largest of the nine digit masses over original blanks, using StableMax normalized over all eleven classes.
3. Use observations through eight to choose one lane. Advance it six more ordinary macros and keep the most confident grid including the saved answer, breaking ties in chronological order. Active work is 6 + 3 × 2 + 6 = 18 macros, with longest backbone path 14. The serial comparison uses the same exit and keeps the best prediction from six through eighteen. Equal split instead takes two further steps per lane. The matched reset control replaces tentative digits with two different 16-position answer-state resets.

For supervision and offline evaluation, [roll.py](roll.py) ran all three possible continuations. [learn.py](learn.py) trained a shared scorer on exact outcomes, within-puzzle ranking and fraction correct. The joint scorer sees comparisons with the other lanes and the saved answer. The independent, prefix and incumbent-aware rivals remove different sources of information. All use the same fitting schedule. Only 223 of 1,377 active training puzzles and 10 of 87 active calibration puzzles offered different binary outcomes across lanes. The training sample for choosing between lanes was small.

## Prespecified results

The right column is a diagnostic subset chosen using the reference answers. Its membership is unavailable at inference. Fits are reported in seed order 17, 43, 107.

| Policy | Exact / 1,024 | Exact among 152 with no correct lane at eight |
|---|---:|---:|
| Adaptive serial | 891 | 33 |
| Equal split | 901 | 29 |
| Matched reset | 890 | 32 |
| Continue most confident | 902 | 30 |
| Continue unedited | 893 | 21 |
| Joint | 895 / 902 / 902 | 23 / 30 / 30 |
| Independent | 899 / 903 / 901 | 27 / 31 / 29 |
| Prefix | 895 / 904 / 901 | 23 / 32 / 29 |
| Incumbent-aware | 902 / 899 / 904 | 30 / 27 / 32 |
| Joint with off-pivot records exchanged | 900 / 902 / 903 | 28 / 30 / 31 |
| Hindsight choice among the three extensions | 923 | 51 |

Across fits the joint advantage over serial was +0.85 percentage points (paired 95% interval −0.26 to +1.99), below the +2-point criterion. Against confidence it was −0.23 points (−1.04 to +0.62). Equal split gained 27 and lost 17 against serial (+0.98 points, −0.29 to +2.25) and gained 28 and lost 17 against reset (+1.07 points, −0.20 to +2.34). Both the primary and secondary tests failed. Intervals use 10,000 paired puzzle bootstrap draws, averaging fits within each puzzle. Fixed native depths 16 and 18 solved 886 and 891 respectively. Crossed records did not reliably hurt the joint scorer. This study tests selection of one continuation and cannot establish synthesis of deductions from two lanes.

## Post hoc controls and limits

[decompose.py](decompose.py) separates early coverage from later decisions. On 130 active puzzles a lane was already exact at eight. Confidence found every one and each extension retained an exact answer. Of the 14 serial misses in this group, only lane 1 succeeded on five and only lane 2 on nine. On the other 152 puzzles the three extensions solved none, one, two or all three ways on 101, 30, 15 and 6 puzzles respectively. Three of the 101 were solved by serial depth.

Keeping the same three-lane incumbent and **always extending lane 1** solves 902, tying confidence with 11 wins and 11 losses against it. Always extending lane 2 solves 899. For example, on `71bf6adadb50` the three possible final grids have 39, 81 and 39 correct cells. All three joint fits miss the solution. Confidence and every crossed joint fit find it.

Within this menu, 878 successes and 101 failures are invariant. Only 45 puzzles distinguish choices, and only 29 distinguish the two guessed extensions. A single policy needs 34 of the 45 to reach 912 solves, the +2-point target over serial. Joint gets 17, 24 and 24, while confidence and fixed lane 1 each get 24. The 923 ceiling assumes hindsight, this menu and the same final reader.

### Could we stop earlier?

These are exploratory ledger replays. After the same six-step exit, check **mean** confidence above 0.90 at eight. Serial checks only lane 0. Parallel pays for all three and checks the best. Sequential checks 0, 1, 2 in order and stops at the first qualifying grid. This returns 91, 19 and 18 additional grids respectively, all correct here. If no grid qualifies, either extend the most confident lane by six macros or resume the unedited trajectory to depth 18.

| Schedule and fallback | Exact | Mean macros | Peak macros |
|---|---:|---:|---:|
| Original confidence policy | 902 | 9.305 | 18 |
| Serial with extra exit at eight | 891 | 8.416 | 18 |
| Parallel then confidence | 902 | 8.555 | 18 |
| Sequential then confidence | 902 | 8.162 | 18 |
| Parallel then serial depth 18 | 905 | 9.156 | 22 |
| Sequential then serial depth 18 | 905 | 8.764 | 22 |

The 905 result gains 14 and loses zero against serial but exceeds the original peak budget by four macros. Replays assume reusable states and identical predictions after changing batch shape. The serial gate uses the recorded unedited lane. A serial policy with exits at every depth could be cheaper. These costs exclude control overhead, and sequential evaluation sacrifices parallelism. Replication needs fresh puzzles, matched average and peak work, and measured end-to-end latency.

## Live replay discrepancies

[timing.json](timing.json) checks joint seed 17. Two of 282 active grids differed under compacted Apple GPU execution. [parity.json](parity.json) records identical observations through eight, the same choices and exact reproduction of the offline grids when rerunning the full branches. On `bef9a23c1938` twenty cells changed (52 to 56 correct) and on `b2a50d81b876` eight changed (40 to 37 correct). Both remained unsolved. Seed 17 still scored 895. Exact grid parity failed, and the other fits and post hoc policies have no such live audit.

Median milliseconds per calibration batch of 16 on MPS were 1,082 serial, 1,009 joint, 974 equal split, 1,017 confidence and 977 reset. These are 15 timed batches after warm-up with PyTorch 2.7.0. They do not measure the extra exit policies.

## Reproduction

Run from the repository root with Python 3.12, NumPy, PyTorch and the repository dependencies. This verifies the bundled sources, ledger, original summary and parity records, then regenerates only `decomposition.json`. It needs no checkpoint, training or private data.

```bash
export PYTHONPATH=.:scripts
src=experiments/continuation_value
shasum -a 256 -c "$src/locked.sha256"
python -B -m experiments.continuation_value.decompose
```

### Full reconstruction on Isambard only

**All new fitting, including the small CPU heads, must run on Isambard.** The following commands are for an allocated Isambard compute node in a disposable checkout. The original frozen-model execution used MPS. CUDA results may differ. The [checkpoint and PH8 instructions](../anchor_revision/README.md) describe `WEIGHTS`, `CONFIG` and `PH8`. Set `PRIVATE` to the private research archives, `MATCHED` to the original matched-cohort directory, `ENUMERATOR` to the compiled [checker](../parallel_hypotheses_worlds/enumerate.cpp) and `RUN` to a new private output directory. Membership regeneration writes into the checkout. Keep private inputs, raw grids and weights out of Git.

```bash
export PYTHONPATH=.:scripts
src=experiments/continuation_value
study=experiments.continuation_value
mkdir -p "$RUN"
common=(--weights "$WEIGHTS" --config "$CONFIG" --data "$PH8" --out "$RUN" --batch 16 --device cuda)
python -m "$study.cohort" --private "$PRIVATE" --matched "$MATCHED" --enumerator "$ENUMERATOR" --out "$RUN/fresh.npz"
python -m "$study.roll" "${common[@]}" --split train cal
python -m "$study.learn" "$RUN"
python -m "$study.roll" "${common[@]}" --split fresh
python -m "$study.score" "$RUN"
python -m "$study.deploy" "${common[@]}"
```

`deploy` deliberately raises after writing `$RUN/timing.json` if live predictions disagree. Inspect that file before continuing. To audit the flagged cases in the disposable checkout, run the following separately. The audit reads timing from the source directory and writes `parity.json` there.

```bash
cp "$RUN/timing.json" "$src/timing.json"
python -m "$study.parity" "${common[@]}"
```
