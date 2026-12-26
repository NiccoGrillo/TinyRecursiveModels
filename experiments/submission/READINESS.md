# Evidence for a main-conference paper

26 December 2026 · [Working draft](paper.pdf) · [Scientific priorities](../../docs/parallel_hypotheses/RESEARCH.md) · [C11 intake](../normalized/C11_RETURN.md)

**Strongest current claim.** At matched solver steps, independently trained recurrent reasoners cover different Maze-Hard failures. How much of that gain reaches the user depends on the reader. The [matched retry analysis](../normalized/C9_MATCHED.md) separates changing the weights from resampling. The reliance on a reused public benchmark and an additional trained solver are the main limitations.

**Open claim.** Can a single trained solver preserve these benefits by adapting to a particular partial solve? C11 tests donor-conditioned generation. It does not test a learned response to the recipient's own failed prefix. Treat that as a separate question.

## Evidence needed before claiming an architectural advance

| Claim | Decisive evidence | What could defeat it |
|---|---|---|
| An intervention learns useful alternatives | Strict availability gains on the entire benchmark, newly covered versus lost cases, consistent effects across fits | Fewer duplicates but no increase in solved groups, or results driven by one weak teacher |
| The actual trajectory matters | Higher success with the assigned correction than exchanged, fixed, resampled and magnitude-only controls on the same layouts | A maze-only correction, a restart or generic noise does as well |
| The system improves | Higher strict returns with a frozen reader, paired counts, comparable total and sequential steps, training and storage ledger, synchronized latency | Better oracle coverage, worse live choices or greater unreported work |
| The result transfers | An unchanged interface on a second task or solver with an independently fixed protocol | Tuning on that test set, relying on task rules, or using the generated-maze FPRM result as a public benchmark result |

### Evidence to protect now

* The repeatedly inspected 1,000 public mazes support comparability and hypothesis development. New random draws on them test noise sensitivity only. Before choosing between future variants, fix one evaluation on **unseen original layouts** if an independent source is available. If only separately generated mazes are feasible, label that as external validation and describe the distribution. A new split of already inspected cases cannot recover a blind test.
* Use training-only validation and hold out original puzzle identities across all derived traces. Record per-fold exposure, teacher strength and distinct examples. Keep a single development fit until a mechanism earns independent fits. Validation of the full method needs independent generator fits as well as independent backbones.
* Keep the [released EBR protocol](https://github.com/wwillchen/ebr/blob/5036bda850a3db12f0db381935d1a4cbbfda9c30/evaluators/protocol.py#L65-L82) separate from the local eight-attempt comparison. The released Maze function uses a minimum-energy choice for its pass-at-n column. Report exact, strict and the released shortest metric under their own names. Account for extra teacher fits, reader training, inference calls, archive size, batch and padding. Do not equate step savings with latency savings.
* Put the largest uncertainty on the first page. Main results should show the full baseline and the method, with exact and strict returns, strict availability and cost. Show gains and losses and the mechanism test immediately after. Preserve negative tests and exclusions. A positive screened rescue alone is insufficient.

## If targeting ICML 2027

The [call for papers](https://icml.cc/Conferences/2027/CallForPapers) lists these dates in Anywhere on Earth time. Recheck the live instructions before submission. No author action has been taken.

| Date | Decision |
|---|---|
| 31 December 2026 | Suggested account creation date for anyone still needing an OpenReview profile. Confirm the authors, affiliations and reciprocal-review eligibility. |
| 5 January 2027, expected access | Verify C11 before any new run. Choose one decision-changing comparison. Freeze one confirmation plan and protect time for independent reanalysis. |
| 10 January, internal target | Decide whether the core result is a method or an empirical finding. Keep the claim that stands on completed evidence. Avoid relying on unfinished training in an abstract. |
| 14 January | Complete title, abstract and author list due. The call allows reordering after this date, with no author additions or removals. |
| 22 January | Full paper and supplement due. The [author instructions](https://icml.cc/Conferences/2027/AuthorInstructions) specify the official LaTeX style, anonymous submission and an eight-page main body. The linked three-page working draft identifies the repository and needs a separate anonymous submission build. |
| 28 January | Check the fee or waiver requirement in the call. The listed standard submission fee is $20. |

[Contribution guidance](https://icml.cc/Conferences/2027/ContributionTypes) favors General for a methods paper. If the eventual contribution is a scientific finding about evaluation, judge it separately against the evaluations criteria. The negative-results category requires a consequential, well-supported limitation. An unsuccessful training run by itself is insufficient.

### Draft AI disclosure for author review

The [author policy](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors) calls for substantive uses, verification and reproducibility details. Use an unnumbered section before references in the anonymous submission. Update this account to reflect the final project and the checks the human authors actually complete.

> We used OpenAI Codex and supporting language-model agents to develop and challenge hypotheses, review prior work, help derive analytical bounds, design controls, implement experiments, prepare and monitor cluster runs, analyze recorded outcomes and draft text. Automated checks included source and artifact hashes, tests on synthetic records and reproduction of reported counts from saved grades. We separated proposed interventions from measured solver outputs. The learned solvers and reader produced the grid predictions. The language-model agents did not grade the routes.

Before submission the human authors should independently read the decisive sources, verify assumptions and derivations, replay the main counts from original evidence, assess failure cases and record those checks. Document additional AI uses if they enter the reported methodology. Remove author-identifying metadata, private paths, live links to the research fork and internal job identifiers from the review package. Preserve upstream attribution in the repository. Distribute only material that can be shared under its license.
