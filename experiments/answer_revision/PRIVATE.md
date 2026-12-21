# Can a single attempt revise its own answer?

This is a **secondary, exploratory comparison**, chosen on 21 December 2026 after seeing early development results and before evaluation. The [locked primary](EVALUATION.md) asks whether reading another proposal adds anything beyond private revision. A different question remains if a model using only its own history can already revise well. How does adding four private drafts compare in success and runtime with independent starts or bounded edits?

The analysis uses only frozen output flags, choices and timing receipts. It changes no inference policy, checkpoint, primary comparison or decision rule. No private result can replace the original primary. All intervals and sign tests here are descriptive, unadjusted for looking at multiple comparisons. A new locked experiment is needed to confirm a finding.

## Hold the original eight proposals fixed

Compare the separately trained private model with every ordinary width from eight through twelve and all three one-site procedures. The model adds four drafts from the first four starts. Each worker sees the puzzle, its own anchor and the anchor’s probability histories at steps 18, 30 and 42. The private network uses that same record in both input slots. All methods use the frozen reader. The original eight together with up to four additional starts are the matched comparison. Repeat widths nine through twelve using the fully simultaneous implementation with the same random draws. Rounding can change the original eight in that implementation. The separate results show that sensitivity. Width eight itself is already simultaneous.

A panel consists of one layout and one solver fit. For each panel record whether any proposal is valid, whether the returned one is valid, and whether a valid answer went unselected. Private minus rival in returned success equals the change in availability plus the reduction in overlooked solutions. Report both directions of each switch, average the two solver fits equally, and show each separately. The main descriptive outcome is a valid shortest route that preserves the rest of the maze. Also show shortest-path flags and exact reference agreement.

On panels where all eight original grids failed, distinguish having a new solution from returning one. Count the overlap of private solutions with those available to each site method and their union. Each site method scores up to 16 edits per anchor and retains just one per anchor. **The archive contains only those four retained drafts per method.** An apparent private-only recovery could have been present among discarded edits. The union is an overlap diagnostic with hindsight and has no deployment timing. Overlap counts panels with a valid solution in each set, even if those solutions differ. A multi-cell repair describes the actual returned grid relative to its own anchor, without ruling out a different one-cell solution.

## How uncertainty and cost are measured

Each layout is a single sampling unit shared by both fits. Resample whole layout IDs 20,000 times with seed 27611, including ineligible layouts when computing conditional ratios. The full-sample mean gives both fits equal weight. On failed panels, pool eligible panels across fits and divide by their total count in each draw. Give two-sided 95% percentile limits at fixed fits. A null interval means no observed variation or no eligible observations. Sum signed changes over fits within each layout. Report an exact two-sided sign test on the nonzero sums and an exact two-sided sign-flip tail for the total, retaining magnitudes one and two. The latter assumes independent, exchangeable signs conditional on magnitudes. Neither assumes thousands of independent training seeds. Opposing gains and losses on one layout cancel in both tests. If every sum is zero, the sign statistics are null. Where the exact probability is too small to represent, use its base-ten logarithm.

Report GPU time by solver on the same twelve development blocks of sixteen inputs. Resample matched blocks for latency differences and throughput ratios. The ordinary width timing proxy uses the faster complete timing vector fixed by the original protocol. It does not time the split execution used for the matched accuracy estimate. For the simultaneous sensitivity comparison use the actual shared-draw packed timings. Ratios above one favor private revision. Time per maze is the measured batch duration divided by sixteen. It is specific to that hardware and implementation and excludes queueing. Reader and solver costs are shared. The private module's fit cost is additional.

## Reproduce

After both training pairs and both evaluation receipts pass their checks, run the following command at the repository root.

```bash
python -m experiments.answer_revision.private_comparison --out experiments/answer_revision/evidence/private_comparison.json
```

The [supplement](private_comparison.py) runs the full [original audit](report.py) first. It reads no grids, network weights or model predictions beyond deidentified decision records. Run the [synthetic tests](test_private_comparison.py) with `python -m pytest -q experiments/answer_revision/test_private_comparison.py`.
