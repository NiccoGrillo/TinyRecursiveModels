# Learning which answer to keep · 20 December 2026

**A learned reader made much better use of the same guesses.** On 16,384 unseen 30 × 30 mazes, the linked reader selected a shortest path 98.337% of the time. Archive energy selected one 96.780% of the time. The case for passing information between attempts remains weak. The [longer study](../history_control/README.md) was designed before inspecting these scores because two simpler readers appeared to have converged unevenly in development.

## The same 24 answers, different winners

Two ordinary frozen solvers each ran eight attempts per maze. We recorded each complete answer at 42, 84 and 168 descents. The learned score ranks intact answers with no route checker at inference. The training signal includes additional shortest-path correctness labels. The test reuses the ordinary solutions from the [conditional edit study](../conditional_paths/OUTCOMES.md). Its new contribution is a change in **selection**.

| Selector | Strict shortest | Reference exact | Missed available answers by fit |
|---|---:|---:|---:|
| Energy on final eight | 96.597% | 93.225% | 324, 307 |
| Energy on all 24 | 96.780% | 93.347% | 275, 296 |
| Most frequent whole answer, energy tie break | 97.101% | 93.726% | 224, 242 |
| Individual | 97.556% | 93.716% | 22, 295 |
| Votes at each time | 98.132% | 94.321% | 7, 121 |
| Linked histories | **98.337%** | **94.504%** | 19, 42 |

A miss here requires an acceptable answer among the options open to that policy. The final eight contained one in 97.919% of cases. The full set contained one in 98.523%. Strict and shortest agreed. Exact compares with one reference and can reject a different shortest route. Each mean covers two deployments on the same 16,384 layouts. The [paired intervals](evidence/readers.json) resample layouts 20,000 times after averaging over fits. They describe these trained systems. Secondary intervals are descriptive.

The linked reader gained 266 and 267 correct decisions and spoiled 10 and 13 against archive energy. This is **+1.556 percentage points [1.398, 1.721]**, with +1.563 and +1.550 by fit. Exact gained 1.157 points [0.998, 1.318]. Of 533 strict rescues, 136 required a solution that had disappeared by 168. The other 397 had a correct final option as well. Net, 510 of 571 previously recoverable mistakes disappeared, or **89.3%**. The remaining 545 wrong choices split into 61 missed solutions and 484 cases with no shortest solution to select.

The [post-decision audit](evidence/failure_types.json) classified the 533 replaced errors as 438 broken paths and 95 valid but longer paths. The 23 newly introduced mistakes were eight broken and 15 longer. Of the 61 remaining recoverable errors, 17 were broken and 44 were longer. This breakdown is consistent with a learned check for breaks and a learned preference over path sizes. It cannot identify the algorithm implemented by the reader.

## Which information mattered?

* **Primary comparison.** Linked minus individual passed the [predeclared rule](READERS.md) at +0.781 points [0.681, 0.882]. The two net gains were only 3 and 253 decisions. Crossing the reader seeds with the opposite solvers moved the large effect to the other solver. The weaker fit of the individual model explains much of the apparent advantage.
* **Votes.** Linked minus votes averaged +0.204 points [0.143, 0.269]. It lost 12 net decisions on one fit and gained 79 on the other. The required two positive effects failed. Exchanging reader seeds again reversed which solver had the advantage.
* **Break the links.** Rotate the early histories in opposite directions and keep the answers and votes intact. Accuracy reached 98.428%. Restoring the recipient's current symbol gave 98.431%, improving on intact links by 0.095 points [0.052, 0.137]. Preserving the recipient's entire record and scrambling only peers changed zero picked indices across 32,768 decisions. This intervention gives no evidence that the peer links were useful. Zero changes cannot prove equivalence in general.
* **Symbol counts.** Removing only the explicit linear count term reduced linked accuracy to 98.010%, a decrease of 0.327 points [0.250, 0.406]. The nonlinear scoring head still sees counts. This intervention cannot measure their entire contribution.

The strong selection gain and weak mechanism evidence can coexist. A reader can learn to reject an implausible route from the input and the proposed answer alone. The [control with its own history and anonymous votes](../history_control/PLAN.md) tests that explanation more directly after longer training.

## Where should the next 42 steps go?

![Strict success by solver work and elapsed time for energy and individual scoring](evidence/performance.svg)

At **336 descents**, four starts read twice and eight starts read once each provide eight answers. Individual scoring reached 96.848% and 96.860% in 45.05 and 44.07 ms per maze. Deeper minus wider was −0.012 points [−0.131, 0.107]. Energy gave +0.092 [−0.040, 0.226]. The interaction was −0.104 [−0.217, 0.009]. There is no clear winner here. With two attempts of 168 descents the individual reader reached just 96.552% and cost 75.49 ms.

At **1,344 descents**, a different random draw on the first 1,024 layouts gave the following. These are exploratory comparisons of the same inputs. Energy and individual scoring include earlier stops. [Terminal-only results](../conditional_paths/OUTCOMES.md) use fewer answers.

| Starts × depth | Answers | Energy | Individual | Individual ms per maze |
|---|---:|---:|---:|---:|
| 8 × 168 | 24 | 97.119% | 97.656% | 299.23 |
| 16 × 84 | 32 | 97.461% | 98.242% | 180.25 |
| 32 × 42 | 32 | 97.314% | 98.193% | 176.52 |

Batch size was 16 on the main curve and four in the wide draw. Each timing covers solver initialization through retrieval on one GH200. Accuracy uses common prefixes. Timings use compact launches at the actual width. Scoring already resident panels with the linked model alone took 0.206 ms per maze, including duplicate handling and selection. These timings apply to this implementation and hardware.

## Audit

The [six 3,200-update fits](evidence/training.json) used 264 GPU-seconds after 3,210 for panel collection. [Scoring job 9685661](evidence/scoring.psv) took 492 GPU-seconds including timings. Candidate generation for evaluation was shared with the controller study. See the [procedures](DIAGNOSTICS.md), [accuracy and timing records](evidence/budgets.json), [saved choices](evidence/jobs/9685661) and [training ledger](evidence/allocation.psv). The two training seeds were fixed. There was no selection of checkpoints on test performance.
