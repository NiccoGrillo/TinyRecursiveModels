# Which changes account for 98.625%?

**The matched released EBR baseline is 96.191%.** Run eight attempts for 168 steps and take the final grid with lowest energy. On the same generated mazes with the same random draws, continuing training and keeping earlier grids raises energy ranking to 96.967%. Our learned reader reaches **98.625%**. The strongest of the eight fixed ranking rules on the continued solver returns the most frequent complete grid and scores **97.406%**. The reader adds **1.219 percentage points [1.035, 1.411]** over that rule.

These are [retrospective controls](README.md) for the [live allocation experiment](../marginal_value/OUTCOMES.md). Its “energy priority” row gives more computation to some mazes using an energy statistic. A learned reader still chooses the returned answer in that row. Here we separately measure what happens when energy chooses the answer.

## Eight shared starts on 8,192 layouts

The first lane is extracted from the same joint run. It estimates the accuracy of returning that one answer. It has no standalone timing. Each EBR trajectory stays unmodified throughout the experiment. A valid shortest route must preserve the input apart from marking the route on empty cells. Exact requires the particular reference route.

| Which grid is returned? | Released strict | Continued strict | Released exact | Continued exact |
| --- | ---: | ---: | ---: | ---: |
| First attempt at 168 | 93.262% | 94.830% | 87.201% | 92.004% |
| Minimum energy among eight at 42 | 96.051% | 96.149% | 89.459% | 92.615% |
| Reader among eight at 42 | 97.244% | 97.739% | 90.570% | 93.706% |
| Minimum energy among eight at 168 | 96.191% | 96.802% | 89.728% | 93.195% |
| Minimum energy among all 24 | 96.228% | 96.967% | 89.661% | 93.347% |
| **Reader among all 24** | **97.324%** | **98.625%** | **90.591%** | **94.350%** |

The 24 grids are eight readings at each of steps 42, 84 and 168. Saving them costs no additional solver updates. Report one released checkpoint on two noise streams and two continued checkpoints on their matched streams. Each continued checkpoint received 12,000 updates. We test four independent reader deployments per solver stream. No voting between readers occurs. The learned selectors were trained with additional labels from the same task.

## Which part helped?

| Change, holding the others fixed at this step | Strict change in points [95% interval] | Gains / losses | Decisions |
| --- | ---: | ---: | ---: |
| Use continued weights, terminal energy unchanged | +0.610 [0.171, 1.050] | 481 / 381 | 16,384 |
| Keep earlier readings, still use energy | +0.165 [0.031, 0.299] | 77 / 50 | 16,384 |
| Replace energy with the reader over the same 24 grids | +1.659 [1.447, 1.881] | 1,089 / 2 | 65,536 |
| Continue five of sixteen by learned gain instead of everyone | −0.006 [−0.018, 0.000] | 0 / 4 | 65,536 |

This accounting follows one order of changes. Interactions matter. For example, on the released checkpoint alone, changing from energy to the reader over the same 24 grids adds 1.096 points [0.906, 1.295]. No attribution to a single training mechanism follows. The final row uses the actual compact predictions from the earlier allocation experiment. Its four losses occur on a single layout.

## What about confidence or voting?

All [seven additional rules](CONFIDENCE.md) were specified before replay. The most frequent grid is the mode. It need not appear in a majority of slots. Ties use mean confidence, then the earliest slot. Probability summaries see the original blank positions. These comparisons are descriptive. All selectors see the same 24 full-depth grids within a stream.

| Ranking rule | Released | Continued |
| --- | ---: | ---: |
| Minimum energy | 96.228% | 96.967% |
| Mean probability | 93.799% | 97.321% |
| Mean log probability | 93.799% | 97.345% |
| Weakest confidence | 93.591% | 97.345% |
| Lowest entropy | 93.817% | 97.095% |
| Most frequent complete grid | 94.043% | 97.406% |
| Hamming medoid | 93.933% | 95.496% |
| Probability consensus | 93.890% | 95.844% |
| **Trained reader** | **97.324%** | **98.625%** |
| Correct option available | 97.327% | 98.651% |

Versus frequency the continued reader gains 807 decisions and loses eight. Its effects are +1.224 and +1.215 points for the two solver fits. Of the 901 errors it makes, 884 have no valid answer anywhere in the archive. A perfect selector could improve by at most 0.026 points. Further improvement at this depth mostly requires generating more valid answers. This result measures learned verification under supervised training. It says nothing about whether an architectural mechanism combines deductions from failed starts.

## Does the short reader still win against stronger controls?

We asked this question after inspecting the original comparison. Give the continued solver 24 grids, select the most frequent and compare against a reader that only sees the eight early grids. The reader wins 549 decisions and loses 331. Of those losses, 328 lacked any correct early answer. Success rises from 97.406% to 97.739% at one quarter of the solver updates, **+0.333 points [0.143, 0.528]**. We did not time frequency separately.

A perfect switch choosing the best returned grid from all eight fixed rules with the answer key could reach 98.303%. The full reader beats even this generous comparator by 0.322 points [0.233, 0.417]. This rules out a switch between these fixed outputs as a complete explanation. It leaves open better ways to combine their raw scores.

Compared directly to the release with terminal energy, our full system improves by **2.434 points [2.048, 2.827]**, gaining 2,113 and losing 518 decisions. This comparison changes the solver, the eligible grids and the ranking rule. For attribution use the within-panel comparison. The [exploratory report](evidence/diagnostic.json) preserves signed contrasts and the short-versus-full breakdown. The intervals are unadjusted. Run `python -m experiments.native_comparison.diagnostic --out /tmp/diagnostic.json` after rebuilding the replay.

## Can the weaker solver add anything?

Both continued archives lacked a correct grid on 56 layouts. At least one release archive had a correct grid on 33 of them. In a [retrospective eight-start comparison](MIXTURES.md), we replaced four continued attempts with four release attempts using the same random draws. At step 42, strict success rose from 97.739% to 98.983%. Across the full archive it rose from 98.625% to 99.268%. We need measurements on new layouts with both models actually running. Each deployment here ranks already generated whole answers. The attempts have no opportunity to communicate.

## Reproduction and time

The [replay report](evidence/report.json) checks four archived banks and four supplementary seals, then requires identical indices, returned grids and outcome flags for every previously observed early and full decision. All 131,072 checks passed. No held-out labels enter generation or selection. The two streams and four readers repeat the same 8,192 layouts. The uncertainty calculation resamples 512 entire batches of 16, jointly across streams and fits, 20,000 times. It excludes variation from new fitted models.

On the replay GH200 the continued solver took 176.98 ms per maze using final energy, 177.65 ms using archive energy and 177.76 ms with the full reader. These are averages of synchronized batch times divided by 16 across two streams. In the original live study, full reading took 171.64 ms and adaptive continuation 99.86 ms. Compare timings within each job. The replay makes no speed claim for the untimed confidence controls. [Job 9723358](evidence/allocation.psv) consumed 6,924 GPU seconds. The [package](../replication/packages/native2.txt) and [commands](README.md) reproduce this test. All data come from previously evaluated generated mazes. No official benchmark result follows.
