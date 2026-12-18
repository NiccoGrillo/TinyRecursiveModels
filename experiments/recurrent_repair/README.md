# Learned temporary clues for full-size TRM

[Six-page explanation](../../docs/parallel_hypotheses/notebook.pdf) · [Critics and closest work](REVIEW.md) · [Run instructions](REPRODUCE.md) · [Standalone replication API](policy.py)

**18 December 2026.** A recurrent network learned useful digit probabilities on difficult histories. Asking it to return the whole solution failed. Using its predictions as temporary inputs for two copies of a frozen TRM improved the final selected grids. The same trained network worked at an earlier depth without retraining. The two copies never send information back into the original recurrent state.

## What runs at inference

1. Read all clues. Use the full public MLP TRM at step 16275. One TRM step runs its complete recurrent macro. The [inherited scheduler](../live_pairing/execute.py) starts each of 64 puzzles with six steps. It can spend up to 1,024 active steps across them, at most 126 on any puzzle. It exits stable cases, saves the grid with highest mean leading mass on original blanks, and retires a puzzle when that score reaches 0.98 at a purchase boundary. Decisions use no labels, solver or verifier.
2. On eligible puzzles use a pair of disposable copies at depth six, continue the original four steps, then consider another pair at depth ten. The previous strong rule tries the top two digits at the most uncertain cell in its first pair, then two cells chosen by the sum of the two assignments' probability products in its second pair. After depth ten, all arms alternate four original updates with ordinary one-cell pairs. Unfunded and retired cases stay out. Each pair costs four TRM steps. Within a pair each copy runs one step with extra clues and one after removing them. Only released predictions compete in the archive.
3. In a guided round, feed the [new network](model.py) three snapshots of the original digit probabilities, separated by two TRM steps. The first is at depth 2 or 6. Both internal boards see those 81 × 9 arrays and the clues. One emphasizes the oldest snapshot and the other the newest. The best supported policy needs no probability array from an earlier copy. These internal states are distinct from the two TRM copies created **after** guidance.
4. For each blank let the network's favorite digit have probability q, and let p be TRM's current probability for that same digit. Both are normalized over digits. [Rank](proposals.py) by q(q − p), and supply the best four digits to both copies. Take the remaining blank with the smallest gap between TRM's top two masses. The copies try the learned leader and runner-up there. The rule comes from calibration. It was never differentiated through TRM.

The auxiliary network contains 19,394 learned scalars and four fixed 81 × 81 maps from same-digit statistics of training solutions. The [architecture](LEARNING.md) uses two 9 × 81 × 32 hidden arrays and eight tied gated updates. It mixes the same digit across positions, every digit at the same position and a message from the other memory. A symmetric nonlinear decoder reads the two final states. The training objective combines blank cross-entropy at rounds 2, 4 and 8 for both private predictions and the joint prediction. The frozen backbone has its own training history. This is an auxiliary training study. The position statistics can encode much of Sudoku structure without explicit units. The present results cannot establish transfer to Maze-Hard.

## First test and change of use

[Bank](BANK.md) · [Fit](LEARNING.md) · [Initial test](ASSESSMENT.md) · [Outcomes](evidence/report.json)

A total of 30,999 of 196,608 new training originals reached the second pair. All five variants used the same training histories, 2,694 calibration histories from 16,384 puzzles, three seeds (17, 47, 83), all 24 epochs and matched shuffles. The frozen checkpoint never changed. Each fit passed gradient, after-cast change, route, symmetry and isolation checks on the cluster. In the first evaluation, 7,850 of 49,152 puzzles reached that pair. On 7,806 all five incoming leading-digit grids and the prior archive were wrong. Each of these failures had a true blank digit absent from all six guesses.

| Reader | Direct recoveries on those 7,806, in seed order | Full solves after using the reader to guide step 10, out of 49,152 |
|---|---:|---:|
| Exchange evolving states | 37 / 23 / 35 | 46,668 / 46,692 / 46,593 |
| Independent until fusion | 26 / 26 / 29 | 46,640 / 46,607 / 46,593 |
| Other initial state only | 29 / 23 / 37 | 46,614 / 46,603 / 46,596 |
| Average earlier attempts | 31 / 24 / 31 | 46,606 / 46,658 / 46,585 |
| Original history alone | 8 / 8 / 8 | 46,681 / 46,655 / 46,619 |

The direct primary failed. Exchange versus independence gained 11, lost 3 and gained 6 across fits, violating the consistent-seed criterion despite a positive average of 0.060 percentage points [0.013, 0.110]. Exchange versus access to the initial states gave +0.026 [−0.017, +0.072]. Replacing the 2,987 final low-confidence grids with the exchange answer gained one and lost 42 per seed. The unmodified policy solved 46,179, another four ordinary steps solved 46,212 and the next natural search purchase reached 46,257. These extra-work controls have separate charges.

[Calibration pilot](PILOT.md) · [Steering decision](FOLLOWUP.md) · [Outcomes and examples](evidence/steering.json)

The pilot selected the five-clue rule with the pooled seed-17 fit on calibration, reaching 571 immediate correct archives versus the reference's 425 and the best untrained template's 456. The two test passes in the table used the same evaluation inputs. The full search with pooled guidance gained 427, 479 and 406, or +0.890 points [0.778, 0.999] over the reference. The best calibration-selected untrained template solved 46,197. Full exchange versus the original history alone gave −0.001 [−0.071, +0.070]. The new use worked. Reading earlier trial outcomes did not earn a claim.

![Matrix work and timing for the first evaluation](performance.svg)

## Replication on another 49,152 originals

[Locked protocol](REPLICATION.md) · [Results and paired intervals](evidence/replication.json) · [Timing and interaction recheck](evidence/review.json)

No new fits. The primary comparison used only the original history at step ten, retaining the usual first pair. It passed against the earlier search and against the calibration-selected untrained rule (+1.079 points [1.000, 1.162]). The two-round variant was a prespecified secondary. It beat each single timing in all seeds, by +0.676 [0.596, 0.756] against late and +0.537 [0.455, 0.617] against early.

| Guided rounds | Exact solves per fit | Wins versus reference | Losses | Mean change in points and paired 95% interval |
|---|---:|---:|---:|---:|
| Earlier search | 46,094 | — | — | — |
| Step 10 | 46,645 / 46,617 / 46,617 | 692 / 664 / 667 | 141 / 141 / 144 | +1.083 [0.985, 1.183] |
| Step 6 | 46,741 / 46,683 / 46,660 | 729 / 695 / 672 | 82 / 106 / 106 | +1.222 [1.118, 1.325] |
| Both | 47,007 / 46,960 / 46,909 | 1,084 / 1,050 / 1,023 | 171 / 184 / 208 | +1.759 [1.626, 1.888] |

* The late model versus skipping the ordinary first pair gained 26, 6 and 29 with an interval spanning zero. Skipping returned all four steps to the pool. The population reaching the second pair grew from 7,858 to 9,120.
* Sending the second copy to a different fifth site gave 46,679 / 46,647 / 46,611. Keeping a common site changed final accuracy by −0.039 [−0.090, +0.010]. The first copy was identical. This test gave no clear advantage to conflicting guesses.
* Pooling previous released predictions instead of using only the ordinary history at ten lost 95, 7 and 4 solves, −0.072 [−0.147, +0.003]. This does not resolve what a reader trained on guided failures would learn.
* At seed 17 on one GH200 the old and double schedules took 6.065 and 5.748 s per 1,024 puzzles, including proposal, padded execution and selection. Double was faster in 45/48 waves. The saving was 317 ms [266, 370]. Padded matrix work fell 5.90% including the reader. Active TRM steps fell from 735,000 to 692,128. The new network ran on 21,361 actual and 24,576 padded rows.

![Cost and accuracy on the replication at seed 17](replication.svg)

## Stronger controls on another 32,768 originals

[Decision before training](CONTROL.md) · [Results and costs](evidence/controls.json) · [Independent replay and caveats](REVIEW.md)

**The history claim failed.** Six additional fits saw only the latest TRM prediction during training and evaluation. The duplicated version repeats it exactly, so the two internal memories coincide. The stronger alternative supplies a flatter and sharper encoding of that same prediction to preserve distinct internal views. All three possibilities use the same maps, width, seeds, initialization, labels, optimizer, sample order and number of epochs. The protocol required a gain over both. The single-snapshot rival with two views was competitive in accuracy and elapsed time.

| Rival to three snapshots at both depths | Whole grids, in seed order | Three snapshots minus rival, per seed | Mean change in points and paired 95% interval |
|---|---:|---:|---:|
| Previous search | 30,688 | +614 / +627 / +578 | +1.850 [1.658, 2.044] |
| Mean prediction, five clues | 30,709 | +593 / +606 / +557 | +1.786 [1.628, 1.944] |
| Position statistics, five clues | 30,582 | +720 / +733 / +684 | +2.174 [1.976, 2.370] |
| Latest repeated | 31,299 / 31,290 / 31,212 | +3 / +25 / +54 | +0.083 [0.008, 0.163] |
| Latest, two views | 31,290 / 31,291 / 31,291 | +12 / +24 / −25 | +0.011 [−0.090, 0.111] |
| Reuse the step-six estimate | 31,285 / 31,278 / 31,260 | +17 / +37 / +6 | +0.061 [0.005, 0.120] |
| A only at the two guided trials | 31,120 / 31,143 / 31,105 | +182 / +172 / +161 | +0.524 [0.466, 0.588] |
| Three snapshots, both copies | 31,302 / 31,315 / 31,266 | — | — |

The mean prediction and position statistics rules won their respective calibration families on 16,384 puzzles. They use the same four common clues plus a fifth split. They scored 15,278 and 15,211 on calibration. The latter uses a supervised position map with the largest of the five tested coefficients. Neither simple rule accounts for the benefit of the learned network. The study does not compare the learned network to every possible inference rule with access to this prior.

**A second attempt earns its cost.** A-only received a two-step refund at each guided purchase and could spend the savings on later search. Its later ordinary trials still use two copies. With the second guided copy we gained 219 / 222 / 209 solves and lost 37 / 50 / 48, finishing ahead on all 32 waves after averaging fits. In [194 / 204 / 186](evidence/review.json) of those wins, B gave a new exact archive at a guided trial where the previous archive and A missed. This diagnostic explains a pathway. It cannot isolate the effect of B from the rest of the schedule. The strongest single-snapshot fit faces no corresponding A-only comparison here.

At seed 17, the two guided copies spent 25,038 more active steps through the second trial than A alone, then saved 30,620 later. On the full sample, 462,180 active steps and 550,400 padded steps compare with 467,762 and 558,720 for A alone. The elapsed saving was 94 ms per wave [49, 138]. Against the previous search the saving was 358 ms [294, 418] and padded matrix work fell 6.49%. The two-view reader took 5.781 seconds per wave against 5.784 for three snapshots. The timing difference is unresolved.

![Paired improvements alongside independently measured costs](controls.svg)

**Next decision.** Freeze the first guided pair and test a second-round reader on the results of those actual trials. Keep the guess identities in the controls, including when released answers are withheld. A change that merely avoids repeating guesses should not receive credit for learning from consequences. See the [competing explanations](REVIEW.md).

## Evidence boundaries

All results count native exact grids on 81 tokens after selection. Direct digit predictions restore givens, as specified above. The first comparison recorded one final native grid with a changed clue among the low-confidence survivors. Clue restoration still left the gap to the direct exchange reader. The headline scores use native grids. We did not filter outcomes on selected answers or use labels in the solver.

These are disjoint **internal development** splits of the pinned Sudoku-Extreme training file. We excluded known IDs and available digit-canonical duplicates and independently certified unique answers. Geometric duplicates and possible pretraining overlap remain. No official benchmark, Maze-Hard transfer or superiority over other published systems follows. The previous 896 holdout remains sealed.

Each fit runs independently at prediction time. Means describe three fits, never a voting ensemble. Intervals use 10,000 paired bootstrap resamples of entire waves of 1,024, preserving the 16 cost-sharing groups of 64. Each sample averages the three within-puzzle effects. This quantifies puzzle variation conditional on the trained fits. The direction for a confirmatory claim must also agree across seeds. Secondary contrasts are reported without family-wise selection claims. Costs use synchronized GPU runs on a GH200 120 GB, PyTorch 2.8.0a0+5228986c39.nv25.05, width 64. Matrix multiply-accumulates (MACs) per TRM step are 12,816,243,200 and per reader pass 216,553,824. The estimates omit elementwise work. Elapsed time includes ranking, padding and selection. Pool limits bound active TRM calls. We measure elapsed time and auxiliary compute separately.

[Replay instructions and job records](REPRODUCE.md) link the private checkpoint locations and hashed public outcomes. No weights or full problem arrays are in this directory.

### Resource ledger for this revision

| Phase | Jobs | Allocated GPU-seconds | Maximum allocated tensor memory per job, GiB |
|---|---:|---:|---:|
| [Training and calibration histories](evidence/bank-cluster.json) | 4 | 1,458 | 0.66 |
| [Five variants, three fits each](evidence/train-cluster.json) | 3 | 2,437 | 6.09 |
| [Calibration pilot](evidence/pilot-cluster.json) | 1 | 244 | 1.12 |
| [Direct answers](evidence/evaluate-cluster.json) | 4 | 976 | 0.87 |
| [Learned guesses](evidence/proposal-cluster.json) | 4 | 1,564 | 4.06 |
| [Independent replication](evidence/replicate-cluster.json) | 4 | 1,918 | 2.75 |
| [Standalone parity checks](evidence/policy-cluster.json) | 1 | 165 | 2.28 |
| [Six snapshot fits](evidence/snapshot-cluster.json) | 3 | 919 | 6.47 |
| [Simple control selection](evidence/control_cal-cluster.json) | 2 | 316 | 3.56 |
| [Fresh control study](evidence/control_run-cluster.json) | 4 | 2,554 | 3.34 |
| **Total** | **30** | **12,551** | **6.47** |

All jobs completed successfully on Isambard, one GH200 per job, 3.486 allocated GPU-hours including startup and validation. The 21 trained networks consumed 3,356 allocated GPU-seconds across six jobs. Peak concurrency was five, the longest reservation was two hours and the longest actual allocation lasted 814 seconds. No outstanding work or cumulative cap. Memory is the PyTorch high-water mark within a job, including combined evaluation where applicable. A pair has width two and serial depth two TRM macros beyond its parent. The network adds eight internal updates before dispatch. Ordinary continuation advances four serial macros per purchase. Reached depths vary with retirement.
