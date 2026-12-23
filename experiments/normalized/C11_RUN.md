# C11 · Learn what four attempts missed

23 December 2026 · [Fixed protocol](C11_LOCK.md) · [Isambard snapshot](evidence/c11.json) · [Notebook](../../docs/parallel_hypotheses/results.html#next)

## Why change both the generator and its training?

The [C7 audit](evidence/roles_overlap.json) found a change in just 97 of 12,000 steered final grids. [C10 Slots](C10_RESULTS.md) changed more answers, but giving the generator a different maze changed aggregate coverage by just one decision. Across 3,000 decisions it added 32 strict opportunities, lost 19 and returned 20 fewer valid routes than ordinary sampling. Training each attempt to be accurate leaves little incentive to correct an error the others share.

The architecture review favored an early, spatial change over another global change. The independent critic challenged whether the generator would ever use the actual predictions. We therefore compare the same architecture with and without access to the first four grids, then substitute different predictions from another draw on the very same maze at evaluation. If unrelated predictions work equally well, a gain could reflect general steering. If the substitute predictions rarely differ, the test has little power.

The objective review favored credit for whole attempts. [Multiple choice learning](https://arxiv.org/abs/1606.07839) motivates rewarding the best member. [Annealed assignment](https://proceedings.neurips.cc/paper_files/paper/2024/hash/1456560769bbc38e4f8c5055048ea712-Abstract-Conference.html) motivates sharing credit early. [Poppy](https://proceedings.neurips.cc/paper_files/paper/2023/file/97b983c974551153d20ddfabb62a5203-Paper-Conference.pdf#page=5) connects a member's contribution to its alternatives. Our supervised loss compares against the same random starts run without steering. It preserves successful starts by matching their predictions and emphasizes errors shared by the first four when all eight ordinary attempts fail. Assigning credit cell by cell to different winners could reward an answer no single attempt produced.

## Four fits, one evaluation

| Isambard job | Generator | Inputs beyond the maze and attempt identity | Training signal |
| --- | --- | --- | --- |
| 9914526 | Solo | None | Individual |
| 9914528 | Solo Team | None | Individual and group |
| 9914529 | Peer | First four grids | Individual |
| 9914524 | Peer Team, primary | First four grids | Individual and group |
| 9915119 | Evaluation | All four final exports | No training |

The [generator](c11_model.py) makes a local change using each solver's own symbol embeddings and decoder directions. The original solver still takes 42 noisy steps per attempt. Guidance lasts through step 39 of each new attempt. The [training code](c11_train.py) differentiates through the final seven updates and checks that this produces identical forward values. Only the generator learns. The [group loss](c11_loss.py) uses training references and normalizes its additional weights within each batch. Multiple valid routes make exact references imperfect supervision.

Each generator sees 8,000 batches of 12 across four [frozen teachers](C7_FOLDS.md). A teacher supplies predictions only for the 250 training layouts it never saw. The deployed solvers instead trained on all 1,000 training mazes. The teacher fits cost 200,000 earlier updates. A generator update includes 12 trajectories per maze with derivative work. Costs differ from the earlier 50,000-update solver and generator fits.

### Training diagnostic at the end of warmup

The [snapshot](evidence/c11.json) records the first 400 updates under `warmup_exact`. Each teacher supplied 1,200 visits to its 250 omitted training mazes. Counts compare all eight attempts with the identical eight ordinary starts. A gain adds the training reference where it was absent. A loss removes the last copy.

| Variant | Teacher 701 gains / losses | Teachers 709, 719 and 727 gains / losses |
| --- | ---: | ---: |
| Solo | 379 / 22 | 25 / 29 |
| Solo Team | 374 / 19 | 31 / 25 |
| Peer | 371 / 24 | 10 / 42 |
| Peer Team | 350 / 18 | 15 / 37 |

The first four missed on 999 of 1,200 visits under teacher 701, versus 119, 119 and 121 under the others. The large pooled training gain can mask damage on stronger teachers. Teacher and held-out subset vary together. These counts describe changing generator weights on repeated visits. They give no estimate of strict test accuracy. Keep the final checkpoint and original comparison fixed. Check transfer separately on EBR 17, 53 and 107.

## How to read the evaluation

The [scorer](c11_score.py) seals every prediction before loading test answers. [Paired analysis](c11_stats.py) keeps all nine decisions per public maze together. It reports strict availability, actual returns, conditional retrieval and lost sole solutions. We time two successive groups of four and the reader, with 84 serial and 336 total solver steps. [Prior replay targets](C9_RESULTS.md) are 8,640 strict opportunities and 8,537 returns in 9,000 decisions for ordinary EBR. The two-partner comparison has 17,576 opportunities and 17,304 returns in 18,000 decisions. These are previous controls. A mismatch suspends claims.

The [training manifest](evidence/c11fit1.sha256) and [evaluation manifest](evidence/c11score1.sha256) pin both source bundles. Each job uses one GH200. The four nine-hour fits and five-hour dependent evaluation fill all five slots. Run [c11_snapshot.py](c11_snapshot.py) from the normalized Isambard root to check the receipts. Keep full predictions and weights on Isambard.

## Follow-up choices after C11

**If strict availability stalls**, try an explicit early branch. [Wang and Zhou](https://arxiv.org/pdf/2402.10200#page=5) explore different early tokens before continuing generation. EBR revises the whole grid. Test whether a brief change to the solver's conditioning can commit different starts to plausible, incompatible regional hypotheses. Release the change and measure whether the preferred alternatives persist, recover solutions and preserve existing ones. Compare fresh starts, equally strong random changes, repeated identical alternatives and distinct alternatives at matched cost. High confidence can also occur on wrong commitments.

**If availability rises and returns lag**, fit one small calibration head on ordinary and guided training predictions. Freeze both generators, hold out whole training mazes for tuning and compare both readers on identical sealed candidates from each source. Check whether the sign of the improvement survives on ordinary panels and whether new rescues cost protected hits. [C10](C10_RESULTS.md) recovered 47 of 49 rescues with constant energy versus 12 normally, yet lost six net returns. This change also affects duplicate handling.

**Only then test feedback.** [RL Tango](https://papers.neurips.cc/paper_files/paper/2025/hash/ad06e23fe0c39b9de6e0cefe3b701f45-Abstract-Conference.html) offers a precedent for alternating generator and verifier updates in language reasoning. Compare adaptation alone with a lagged evaluator trained to predict the added value of a proposed branch over an ordinary continuation. Use matched training outcomes, retain independent reference supervision and separately measure true coverage. A final answer score need not predict future value, as the [step-21 replay](WIDTH_RESULTS.md#can-an-early-reader-decide-which-attempts-to-continue) illustrates. These are proposed tests. They do not change the running protocol.
