# What a second proposal bought late in the solve

[Notebook, pages 1–6](../../docs/parallel_hypotheses/notebook.pdf) · [When correct clues fail](OUTCOMES.md) · [Decision before evaluation](LOCK.md) · [Full report](evidence/report.json) · [Reproduction](REPRODUCE.md)

**19 December 2026.** The policy passed both primary comparisons. On 81,920 fresh Sudoku-Extreme training-file puzzles, returning to a saved proposal at a later funded trial achieved **96.229%** versus 96.002% with the ordinary late action and 95.941% with the prior search. The change over the prior search is 236 grids on average, +0.288 points [0.237, 0.339]. This is a useful search improvement. We did not establish that it requires saving a hidden state, reading previous responses, binding a guess to an outcome, or a particular order. Applying the same unused clues to the live state reached 96.262%. It avoids saving a second state and is a strong practical reference.

## What changed

The [previous network](../consequence_reader/README.md) proposed clues that produced correct grids earlier. Its full-search rival eventually caught up. However, each solver had hundreds of answers the other missed. We kept both proposals available to a single solver. In this experiment a *step* means one TRM macro for one puzzle. The original state and its disposable copies all incur work.

1. The original sees every clue. At step 6 use the 19,394-parameter frozen proposer. Try four shared clues and a fifth disputed digit, first A and then B unless A or the previous archive has cleared 0.98. Each copy spends one step with extra clues and one with them removed.
2. Advance only the original to step 10. The prior proposer supplies two temporary inputs. The trained 19,778-parameter correction sees the earlier guesses and released predictions, then alters the digit scores. Run this revised pair. For later use, store the unused prior assignments and the two hidden arrays at step 10. At this point the puzzle has spent 18 steps in total.
3. Alternate four ordinary steps and a two-copy one-cell trial as before. If funded at work 62, the original is at step 34. **Replace** the ordinary pair with the unused five-clue pair at the stored state, also costing four. Continue from the unmodified live state with the best answer seen so far. The live rival uses exactly those stored clues on the current state. Both arms can retire and reallocate steps normally.
4. Save the native output with highest average leading mass across the original blanks. No test label enters a solve. The individual ceiling is 126 active steps, shared cap 1,024 per group of 64. Work 66 was chosen on the earlier population, then fixed. We make no optimality claim about the timing.

## Final exact grids

| Policy | Whole grids by fit | Mean exact | Wins of saved retry | Losses | Saved retry minus policy, points [95% interval] |
|---|---:|---:|---:|---:|---:|
| Saved retry | 78,809 / 78,836 / 78,847 | 96.229% | — | — | — |
| Keep ordinary late pair | 78,617 / 78,664 / 78,653 | 96.002% | 295 / 273 / 300 | 103 / 101 / 106 | +0.227 [+0.185, +0.268] |
| Prior policy, conditional B | 78,595 | 95.941% | 363 / 380 / 388 | 149 / 139 / 136 | +0.288 [+0.237, +0.339] |
| Same clues, current state | 78,843 / 78,865 / 78,865 | 96.262% | 144 / 144 / 152 | 178 / 173 / 170 | −0.033 [−0.074, +0.009] |
| Two synthetic views, saved retry | 78,844 / 78,842 / 78,818 | 96.234% | 197 / 207 / 227 | 232 / 213 / 198 | −0.005 [−0.044, +0.034] |
| Guesses only, saved retry | 78,818 / 78,832 / 78,843 | 96.229% | 210 / 211 / 216 | 219 / 207 / 212 | −0.0004 [−0.041, +0.041] |
| Try the two proposals in reverse | 78,809 / 78,836 / 78,834 | 96.224% | 60 / 48 / 55 | 60 / 48 / 42 | +0.005 [−0.018, +0.028] |
| Different frozen proposer | 78,791 | 96.180% | 301 / 303 / 317 | 283 / 258 / 261 | +0.048 [−0.003, +0.099] |
| Random pairing, saved retry | 78,818 / 78,809 / 78,820 | 96.211% | 130 / 159 / 154 | 139 / 132 / 127 | +0.018 [−0.011, +0.047] |
| Responses crossed, saved retry | 78,825 / 78,825 / 78,829 | 96.224% | 84 / 94 / 100 | 100 / 83 / 82 | +0.005 [−0.019, +0.030] |
| Only B's response, saved retry | 78,812 / 78,833 / 78,817 | 96.217% | 189 / 180 / 194 | 192 / 177 / 164 | +0.012 [−0.020, +0.044] |
| Late fusion, saved retry | 78,836 / 78,846 / 78,819 | 96.233% | 156 / 160 / 181 | 183 / 170 / 153 | −0.004 [−0.031, +0.023] |
| Two synthetic views, no retry | 78,663 / 78,655 / 78,634 | 96.009% | 458 / 477 / 496 | 312 / 296 / 283 | +0.220 [+0.166, +0.271] |
| Unconditional first B | 78,579 | 95.922% | 378 / 397 / 403 | 148 / 140 / 135 | +0.307 [+0.256, +0.358] |
| Balanced pools, conditional B | 78,688 | 96.055% | 394 / 408 / 422 | 273 / 260 / 263 | +0.174 [+0.112, +0.234] |
| Balanced pools, always B | 78,678 | 96.042% | 406 / 421 / 435 | 275 / 263 / 266 | +0.186 [+0.122, +0.250] |

Rows use seeds 101 / 151 / 211 of the correction, with fixed prior seed 17. Fixed comparators have one score. Each difference averages seeds within puzzle before resampling 80 complete waves 10,000 times with seed 19219. These intervals condition on the trained fits. No extra sample size is gained by repeating a puzzle. The first two comparisons were primary. Other claims have their own [decision rules](LOCK.md), with no broad multiplicity correction.

![Paired differences in final whole grids](comparison.svg)

## Mechanism and limits

* **Same history, different late trial.** On 4,234 / 4,178 / 4,226 common late recipients, the saved intervention produced 417 / 394 / 417 exact releases versus 211 / 211 / 219. The gain was +4.645 points [3.691, 5.586] among recipients, weighting individual recipient–fit decisions and resampling waves. A new exact release followed by an immediate archived answer and final win occurred 284 / 263 / 286 times, against 93 / 97 / 97 in reverse. Every final difference in this comparison came from a recipient. Both proposals repeated earlier input grids on 199 / 238 / 207 recipients. We charged them and counted them as repetitions.
* **Same clues, different states.** The live state produced 464 / 446 / 467 exact releases on those same recipients. The saved version lost 1.179 points [−2.050, −0.318] immediately. Its final difference was −0.033 [−0.074, +0.009]. These data give no reason to spend memory on a full snapshot in the next design.
* **No-response controls.** A proposal given two synthetic views of the original solver gained 181 / 187 / 184 grids with the same retry, +0.225 [0.182, 0.266] over its own ordinary continuation. It finished level with the paired method within uncertainty. A different frozen proposer (parent-47) used at the later slot gained 196 over base. We cannot distinguish its final score from the paired policy reliably. Reversing the order of the two trials changed little.
* **The early result repeated.** The prior exploratory cutoff became a specified secondary here. If we stop immediately after the second pair, the paired proposal gains +0.357 points [0.264, 0.453] over base, +0.149 [0.088, 0.212] over the synthetic views and +0.122 [0.061, 0.186] over guesses alone. It does not consistently improve the final answer over those views.
* **Scheduling.** Conditional first B gained 16 over always buying it, +0.020 points [0.009, 0.032]. Redistributing puzzles once after step six, sorting by observable confidence and dealing across the 16 pools, gained another 93 over base. It used more of the available work. The retry still finished ahead of both rebalanced policies. We have not tested their combination.
* **Individual decisions.** In run 1 on zero-based row 403, B from the saved state solved at work 66. The ordinary pair and the live version both failed by 126. The previous policy had already solved it at 18. On row 455, ordinary B solved at 66, while the saved and live retries both missed and ended at 90. These are the first gain and loss with an immediately successful copy in the winning arm on common late recipients. The [report](evidence/report.json) gives both outcomes and counterexamples to other comparisons.

## Work and speed

| Policy | Active TRM | Padded TRM | GMACs / puzzle | Mean seconds / wave | Max extra CUDA MiB |
|---|---:|---:|---:|---:|---:|
| Saved retry | 1,100,916 | 1,326,464 | 207.647 | 5.549 | 539.6 |
| Keep ordinary late pair | 1,108,556 | 1,329,792 | 208.168 | 5.566 | 539.1 |
| Prior policy, conditional B | 1,112,076 | 1,333,888 | 208.789 | 5.572 | 539.6 |
| Same clues, current state | 1,099,580 | 1,326,080 | 207.587 | 5.548 | 538.6 |
| Two synthetic views, saved retry | 1,101,824 | 1,326,720 | 207.687 | 5.550 | 539.1 |
| Unconditional first B | 1,123,644 | 1,341,696 | 210.011 | 5.603 | 614.2 |
| Balanced pools, conditional B | 1,131,944 | 1,345,152 | 210.551 | 5.618 | 538.9 |
| Balanced pools, always B | 1,144,468 | 1,353,600 | 211.873 | 5.654 | 614.8 |

One GH200 per process. All listed policies ran independently on each of 80 waves of 1,024 puzzles, randomized within wave, with CUDA synchronization and host-side answer transfer. Each auxiliary fit in this table is seed 101. GMACs are billions of matrix multiply-accumulates including both networks and padding. Measured speed includes nonmatrix work. Max extra CUDA allocation is the greatest increase over the live allocation immediately before a timed solve. The largest saved pair of state tensors per wave used 34,367,488 bytes. Peak allocation during the entire evaluation reached 5,296,600,576 bytes with the joint solve. Maximum original depth was 66 steps. Conditional B allows up to 98 sequential macro rounds with concurrent siblings versus 96 for parallel B. At step ten the old and new proposers take eight and four internal updates. The saved policy averaged 23 ms less than base per wave with interval [−48, +1] ms for saved minus base. We do not claim a speed win.

![Time, matrix work and final accuracy](performance.svg)

Five [jobs](evidence/evaluate-cluster.json), one GPU each, consumed 5,752 GPU-seconds or 1.598 GH200-hours. Longest 1,180 seconds, peak five, none outstanding. No new training. The earlier fits had their own training and cost accounting. These are internal Sudoku results on trained readers attached to one public TRM. They establish no score on the official test or Maze-Hard.

## Research decision

We now have a strong late-trial baseline. The [earlier review](../consequence_reader/REVIEW.md) describes the independent alternative proposals. The architectural reviewer proposed the saved trial. Adversarial review added matching late inputs on the live state, reversal, a second frozen reader, and difficulty-balanced pools. The prior prediction that restoring the state would matter failed. The simpler rule of preserving proposal diversity is still viable. Use the best simple controls when building a trainable recurrent model. Do not spend another cycle tuning this trial slot.

[Input-Conditioned Search §3.1 and Appendix D.5](https://arxiv.org/html/2610.18547v2#A4.SS5) already relate recovery to the state and temporary assignments. [Resample the Answer §4](https://arxiv.org/html/2610.16427v1#S4) compares restarting and continuing with perturbed latents. This study tests a fixed price for preserving two different learned proposals. It cannot establish priority for search or a general advantage to restoring a stored state.

The final prelaunch agent sessions were interrupted by a usage limit after the balance implementation and state-identity advice. The lead implemented the synthetic and post-result checks. The archived results and independent arithmetic tests are the basis of the assessment.
