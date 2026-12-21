# Do different checkpoints cover different failures at eight starts?

**Yes, on this retrospective Maze sample.** Keeping four starts from a continued EBR and four from the released EBR raised returned strict accuracy from **97.739% to 98.983%** at step 42. With all three readings it rose from **98.625% to 99.268%**. The released checkpoint is weaker on its own. Its value here is that it often solves layouts for which the continued checkpoint produced no valid answer.

The [original replay](OUTCOMES.md) used 8,192 generated layouts. We chose this comparison after seeing those results. We reused its sealed outputs without fitting, inference or tuning. All intervals are exploratory and conditional on these weights, random draws and reader fits.

## What was available and what was returned?

A valid solution follows a shortest path and preserves the rest of the maze. **Available** asks whether any eligible candidate succeeds. It is an upper bound requiring labels. **Returned** scores the single complete answer chosen by a frozen, individual private reader. At step 42 the reader sees eight grids. The archive has 24 grids, one per start at steps 42, 84 and 168.

| Sources of eight starts | Available at 42 | Returned at 42 | Available in archive | Returned from archive |
| --- | ---: | ---: | ---: | ---: |
| Released, original eight | 97.247% | 97.244% | 97.327% | 97.324% |
| Continued, original eight | 97.748% | 97.739% | 98.651% | 98.625% |
| Continued + released, matched random stream | 99.036% | 98.983% | 99.301% | 99.268% |
| Continued + continued, other stream | 98.254% | 98.239% | 99.060% | 99.031% |
| Continued + released, other stream | 99.033% | 98.983% | 99.313% | 99.281% |

The main diagnostic replaces four continued starts with four released starts on the same random stream. It **adds** valid coverage in 476 cases and **loses** it in 54 at step 42. The corresponding counts for the archive are 253 and 40. These counts include both half assignments and both streams, giving 32,768 paired observations on the same 8,192 layouts. At step 42, 1,902 of the 1,907 improvements in the reader's returned answer came from having a valid candidate where none existed before. Those counts include four separate reader deployments.

| Change at fixed depth | Available, points [95% interval] | Returned, points [95% interval] |
| --- | ---: | ---: |
| Matched-stream mixture minus continued, 42 | +1.288 [1.068, 1.517] | +1.244 [1.026, 1.472] |
| Matched-stream mixture minus continued, archive | +0.650 [0.491, 0.815] | +0.643 [0.487, 0.809] |
| Other-stream released minus other continued as second source, 42 | +0.778 [0.577, 0.989] | +0.744 [0.538, 0.956] |
| Other-stream released minus other continued as second source, archive | +0.253 [0.101, 0.409] | +0.250 [0.101, 0.408] |

Changing the other stream’s checkpoint tests whether the release adds something beyond using both continued fits. For instance, keep four outputs from continued seed 17 and compare four from continued 53 with four from the release on stream 53. Repeat with the roles of the streams reversed. In contrast, changing only the released half's stream changed returned accuracy by 0.000 points [−0.037, 0.038] at 42 and +0.013 [−0.019, 0.047] in the archive. Using two streams of the released weights alone added +0.061 [−0.024, 0.146] and +0.018 [−0.061, 0.098] points, respectively, over the corresponding split single stream.

The result persists when rotating a smaller two-lane group through four disjoint positions. With six continued and two released starts from the same stream, the reader returned 98.954% at 42 and 99.263% from the archive. Reversing the proportions gave 98.845% and 99.192%. These checks do not determine an optimal split.

**Additional comparison chosen after seeing the fixed-depth results.** The 4+4 matched-stream mixture at step 42 exceeded the original continued archive by +0.385 points [0.204, 0.568] in availability and +0.358 [0.177, 0.543] in returned accuracy. The corresponding trajectory counts imply 336 versus 1,344 individual descents. The cost of physically running two checkpoints together remains unmeasured.

## How to reproduce the comparison

1. Rebuild the [native replay report](report.py) and verify its saved digest, four source banks, choices, historical parity and sealed records through the [existing audit](diagnostic.py). The archived source runs each generated eight starts. For this counterfactual, keep exactly eight lanes in total. Every reading of a lane comes from the same source.
2. On stream 17, keep lanes 0–3 from continued seed 17 and lanes 4–7 from the release on that stream. Then swap the halves. Repeat on stream 53. Each retained output uses its original lane's random draws. For the other-stream control, the second source instead uses the complementary lanes of the other stream. The released weights are identical across streams. The two continued checkpoints differ.
3. For each eligible half separately, identify equal grids and keep the lowest-energy occurrence, earliest clock then lane on ties. Compare only equality of the duplicate IDs among eligible slots. An excluded slot can never supply an energy, score or grid. Keep duplicates across the two sources. Rank surviving candidates by the same reader's stored per-grid score. Break ties in the original clock and lane order. Use the separate early scores at 42. The [private reader](../answer_archive/reader.py) scores candidates independently. Each reader makes its own decision without outcome flags. There is no vote or averaging of scores across readers.
4. Repeat this partition and ranking procedure with unchanged weights and the original stream on both halves. At 4+4, splitting duplicate handling changed **zero** strict outcomes for either checkpoint family at either depth compared with the original joint ranking.
5. Average each paired difference across both half assignments, both streams and, for returned success, the four readers. Then resample the 512 intact batches of 16 layouts 20,000 times at seed 27611. The intervals are two-sided 95% percentiles without multiplicity adjustment. Repeated assignments and readers add no independent examples. Some other-stream continued pairings recur exactly when the anchor and halves both swap.

The [machine-readable results](evidence/mixtures.json) use C for continued and R for released. The first source names the anchor stream. Each difference is left policy minus right policy.

```bash
python -m pytest -q experiments/native_comparison/tests/test_mixtures.py
python -m experiments.native_comparison.mixtures --out experiments/native_comparison/evidence/mixtures.json
```

The replay establishes complementary errors at fixed eligible width. It gives no evidence that one trajectory learned from another. A fresh comparison should actually run both checkpoints in four-lane groups, recheck precision and ranking under that packing, and measure end-to-end time and memory against both single-checkpoint controls. The generated sample supports no claim about official benchmark scores.
