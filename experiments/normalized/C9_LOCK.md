# C9 · Can one EBR learn two useful search strategies on the original training schedule?

22 December 2026 · Maze-Hard · fixed before launch

## Why this test

The [C8 pilot](evidence/c8_results.json) showed more reference grids with two roles than with either role alone, even under ordinary supervision. Across the two-role fits, the extra effect of paired supervision on mixed exact availability was +0.42 points (95% interval −0.45 to +1.27). That pilot duplicated inputs and linked the two attempts’ stopping decisions. Even its all-shared controls showed unusual failures. C9 asks if the simpler architectural change suffices. This is a new question after seeing C8. The public test has been inspected repeatedly.

## Fixed fits

Use the [original fast EBR training setup](LOCK.md) and 1,000 supplied training mazes. No additional data, input augmentation, route rules, warm starts, test supervision or early checkpoint selection. Each fit gets 50,000 updates with 64 independent rows and the original halting, noise, reset, gradient, optimizer and loss code. Draw 64 incoming records on each update. A retained row can continue its old maze. No paired loss, duplication or synchronized stops.

For seeds 17, 53 and 107, apply [the same C8 weight split](c8_energy.py) in both recurrent energy blocks. Rows 0–31 use role A and rows 32–63 use B for every descent. A keeps the native initialization. B draws four attention and feed-forward output matrices at seed 810000 + training seed. All other parameters are shared and trained by both roles. Each role uses 1,773,064 parameters out of 2,297,352 stored. A fourth job uses seed 17 and the same half-batch calls with tied weights to check for implementation effects. The new tied fit and original A1 may diverge due to different gradient reductions. Comparisons with C8 change a bundle of training choices.

## Evaluation

Use only the final EMA. For each seed, load the corresponding frozen original A3 local reader and A1 EBR. A1 jobs in seed order are 9772335, 9772336 and 9772337. The reader was trained on its own A1's outputs. This can favor A1. Also report energy, whole-grid vote and the reference or valid solution available among all candidates.

Run all 1,000 test mazes in order. Each policy gets 8 attempts at 42 steps, 336 descents per maze in two consecutive groups of four. Use the same three streams as C8, substituting the current seed for 17 in 86000000 + 100000 × seed + 100000000 × repeat + 100 × batch (zero-based). Preserve the initial state and noise of every slot. Run AA, AB, BA, BB with four slots per letter, the matching A1 alone and with either of the other A1 fits in the second half, and the all-shared control at 17. Check slot identity across policies. The two-A1 ensemble doubles solver training and storage. Measure warmed, synchronized generation plus selection at batch 16 on one GH200, separately from grading. Keep every solver decision fixed before opening test answers.

### Secondary diagnostic on identical candidates

The [C8 audit](evidence/c8_audit.json) shows large role-dependent energy offsets and selective failures. In addition to the unmodified reader, replay all panels with (i) every energy fixed at 600, the reader’s zero normalized input, and (ii) in mixed panels shift both four-attempt groups to the same within-maze mean energy while preserving within-group differences. Use the pooled mean as the common center. Leave homogeneous panels unchanged for (ii). Apply the same energy input to the whole reader and its duplicate handling. Record paired changes against the unmodified reader for each schedule and distinguish alternative valid routes from strict failures. These are frozen ranking diagnostics, with no training and no effect on primary scores or timings. Also replay the same interventions on the two original C8 split fits, reported separately as exploratory. No route labels enter the reader.

## Decisions

The primary endpoint is exact availability. For each seed compare the mean of AB and BA with all A, all B and the original single EBR separately. Require positive mean gains in **all three seeds** against each comparator and a positive lower two-sided 95% paired bound across fits for all three contrasts. The full system must also meet the same criterion for exact answers returned by the reader. Both are reported even when either fails. Resample whole layouts 50,000 times at seed 2145307, keeping all fits, repeats and orientations together. These intervals condition on the trained fits. Report strict shortest routes preserving every other cell and the published path metric separately. Report both gains and losses. Gains over two separately trained solvers, role specialization and transfer to new mazes are distinct questions.

If generation replicates and selection lags, preserve the unmodified reader result and diagnose ranking on the saved candidates. If one strong role explains mixed performance, do not claim a benefit from mixing. If the control is weak, retain its result and inspect individual grid errors. Defer scaling the number of roles until the two-role comparison is clear.

Use one GH200 per fit for at most 540 minutes and one dependent scorer for at most 240 minutes with a five-job total cap, including pending requests.
