# Parallel hypotheses · 30 November 2026

Start a resumed session with notebook.pdf, this file, the registered protocols and the live user queue. The base is 2de6e27b20e3decb6f264a58966a4c8aab4d3a8a. Use research/parallel-hypotheses. The latest evidence is in the dated entries below. The previous project's branch and sealed 896-board Sudoku split are separate.

| Date | Decision and evidence |
| --- | --- |
| 27 Nov | Commissioned two independent designs and a literature review. Deferred a proof-by-cases fusion primitive because constructive disjunction and a mean/disagreement recurrent rival already perform the operation. |
| 27 Nov | Registered PH1 and the public ARC bank at 71a689d. Registered the additional serial reader at e8edd81. PH1 missed its continuation gate. A whole-message transplant cannot distinguish final-answer transmission from a useful intermediate. |
| 27 Nov | Registered PH2 at 95d7e7b, after PH1 and before PH2 training. The explicit two-world task separated conditional reads from the final lookup. The selector learned two constant addresses; its candidate set contained every answer. Closed the new-answer advantage on this task. |
| 27 Nov | Reviewed all three seeds, per-query estimates, non-overlap of split groups, and independent post-evidence critiques. Re-ran PH1, PH2 and the ARC scorer; predictions/task records reproduced byte-for-byte. Previous 78 CPU tests and 9 additional focused tests passed. |

PH1 trains both recurrent arms and the older results live in experiments/parallel_hypotheses/results. The serial control is reproduced with
`python -m experiments.parallel_hypotheses_serial.study --out runs/ph1-serial`. The predeclared serial search reached 251, 277 and 368/368 in seed order; report all three. Follow the other per-experiment READMEs for data, reproduction and run policy. Full reconstruction of the toy datasets uses only the source and the saved group memberships. The PH1, PH2 and ARC per-example outputs are under the respective results directories. No third-party checkpoints or datasets are redistributed.

## 27 November decision and current resource policy

Current authorization (28 November) is per job. Ask before a job exceeds ten hours and keep at most five jobs outstanding at any time. Track actual usage for provenance. There is no cumulative ten-hour spending cap. The tested peer write is parked. Both learned experiments used the local Apple ARM CPU with one numeric thread. A second full PH2 run peaked at 309,215,232 bytes RSS and reproduced the complete prediction ledger. PH1 peaked at 44,990,464 bytes. Peak RSS includes the interpreter, runtime, optimizer and corpus.

The distinguishing evidence a new project would need is a natural full-input case where two independently specified, unsuccessful proposals each carry a different needed fact, and patching that fact changes the next operation and yields an answer outside the old candidate set. Include an equally informed serial parent, an online selection/resampling policy, and role-matched donor controls. Audit the supply of operation boundaries. This is a criterion for reopening, not an experiment in progress. The PH1/PH2 reserve groups, Sudoku holdout and ARC evaluation split stay unopened. This entry records the state on 27 November.

## Build the notebook

From docs/parallel_hypotheses run `tectonic notebook.tex` (XeLaTeX plus BibTeX also works with the listed packages and Latin Modern fonts). The source includes companion TeX files and references.bib. The full source audit and links to releases are in prior-art.md.

## Sudoku complementarity audit · 27 November 2026

Of the 76 archived cases, 50 still had two different, wrong endpoints and a serial miss on CPU. The selected blank and proposed pair of digits matched the archived values on 1/76 boards. On 14/50 replay-eligible boards, each branch was correct on at least one cell missed by the other. A chooser with access to the true digits could assemble 0/50 exact boards. The median number of cells wrong in both endpoints was 30. Averaging the endpoint logits solved 0/50 boards. The conditional subset is development evidence only. The CPU replay used no GPU-hours. The registered replay source is e5da9d1. The next proposed experiment is a frozen, site-aligned peer correction against shuffled corrections and untouched continuation. No new architecture training or Slurm job is pending.

## GH200 verification · 27 November 2026

Job 8930277 ran verification revision 44b60c4 on one GH200. Slurm reported COMPLETED, exit 0:0, elapsed 32 s, 0.00889 allocated GPU-hours against the one-job 0.25-hour cap. No additional GPU job is committed. The unused portion of the cap is not transferable to a different experiment. All 76 archived fingerprints passed, 17 boards have reciprocal correct digits, 0 have a fully correct cellwise union, 0 were solved by averaged logits, and the median shared error count is 29. See experiments/parallel_hypotheses_sudoku/gh200-results.json. Private per-board digit grids are under /projects/u6aag/trm-residual/niccogrillo.u6aag/parallel-hypotheses-verify-44b60c4eb21fb6ffee959d051db91365254b1aa8/8930277/private-predictions.json, SHA-256 36a014ae33a6b845b5ffb4dfbf26c0ec3604e393248bba3b2f2824b9b4dab521. The public metrics file matched the remote SHA-256 107d6172f7734488f430ed7765be609f787b3e4f704ae63d6e4411c8956dcb32. The fresh-puzzle intervention is specified separately; its GH200 execution requires a new allocation decision.


## Fresh frozen intervention · 28 November 2026

Ran preregistered b35c80a892bc9f1ee7b3a38d82c2dde2b22bfd6d on one GH200, job 8935747, COMPLETED 0:0, 131 allocated seconds. The 256 development IDs exactly match an independent reconstruction from 7,192 eligible originals. Verified dataset.json against the pinned source digest, train.npz and cohort.json against recorded hashes, and local row data against remote SHA-256 8ee5a56318dde0794d7a94536c39adb9fd058a73e9c9ac8febb723696db1ee49. The holdout was not evaluated. The shared-storage run directory is parallel-hypotheses-peer-b35c80a892bc9f1ee7b3a38d82c2dde2b22bfd6d/8935747 under the project's trm-residual user directory.

Aligned, shuffled, untouched: the same 163/256 solutions. Serial: 166, including five gains and two losses versus aligned. Pooling: 161. Of 51 active interventions, aligned changed first-step predictions on 35; the two post-endpoint rescues were shared with both controls. All 205 no-ops preserved control predictions. Every active dose passed the prespecified tolerance. No training or further dose search on this cohort. Per-instance outcomes and frozen analysis are in experiments/parallel_hypotheses_sudoku/intervention-gh200.json and intervention-summary.json.

## Certified worlds and acquisition · 30 November 2026

Native execution solved both certified worlds on 131/158 when given each admissible clue from the start, 1/158 with an eight-update shared prefix, 128/158 after resetting just the answer carry, and 2/158 after resetting just the workspace. All four spend 24 macro updates per pair. Learned tokenwise retention solved 129, 1 and 127 pairs over three seeds, below the stronger simple controls. On one-clue acquisition, the original warm policy found informative requests on 37/158 each seed. The equally expensive relabelled ensemble achieved 80, 79 and 79. See the notebook and the paired per-parent records under experiments/parallel_hypotheses_{worlds,acquisition}/results. Cluster job 8940029 used 191 s, 8940074 used 476 s and 8977064 used 144 s, each on one GH200. These are distinct studies. Constructed evaluation parents came from the public training source. Results do not estimate ordinary Sudoku benchmark performance.

## Fresh confirmation and completed capabilities · 30 November 2026

| Job | Source | GH200 seconds | Outcome |
| --- | --- | ---: | --- |
| 8977132 | e1b3f0a | 241 | H-only donor crossover 108/128, L-only 0, norm-matched H 108. All 106 initially correct donor pairs persisted. Reset-H versus warm recovered 103 versus 3 intended target pairs. |
| 8977202 | 81dad5b | 77 | InfiLoop native certificate and depth schedule solved 316/316, both on all 158. |
| 8977209 | 81dad5b | 310 | FPRM native stopping solved 311/316, both on 154/158. By 750 ms 297/316, both on 143/158. |
| 8977236 | e644f5f | 112 | Fresh repaired acquisition selected 44/128 informative questions in every seed, versus warm 23/24/24 and frozen ensemble 68/68/68. |
| 8977272 | 460d2e2 | 115 | Untrained maximum disagreement versus maximum average entropy was 62 versus 23 informative requests, with 45 gains and six losses. |

All five jobs completed with exit 0:0. All result files copied here matched their remote SHA-256s before gzip compression. Eight certified-world, routing, capability and acquisition jobs together used 1,666 GH200 seconds. Including the two earlier verification and peer jobs, the project total is 1,829 seconds (0.51 GPU-hours). Maximum simultaneous outstanding was five. Sealed data were never scored. The protected raw boards and checkpoints remain outside Git. The raw metrics and reproducible parent-level summaries live in the results directories for parallel_hypotheses_worlds and parallel_hypotheses_acquisition. Source generation, exclusions and checks are in their manifests and protocols. The independent post-result reviewer checked the numerical comparisons, suggested the exact clue-only query ceiling, and identified the directly decoded H readout as a necessary interpretation constraint.

The current architecture failed its fresh advancement test against the relabelled ensemble. Record the replicated memory and question-selection findings and close this fixed-work branch comparison. For any future cross-branch synthesis claim, require natural full input, independent wrong partials, a new correct output causally dependent on both and a matched serial control. There is no cluster job outstanding.

## Full-input synthesis study · 30 November 2026

The original next-step question is now a registered natural-input experiment. All 512 fresh hash-ranked original Sudoku puzzles were independently certified unique. The 16-sweep hybrid endpoint is frozen at 8ab83e9, the sparse wholly neural recipient at 25d1d8d, and the privileged channel diagnostic at abd5923. Both primary comparisons require the same puzzle to fail upon removing either view and compare aggregate performance against simpler baselines. Each cluster job requests one GH200. The longest wall limit is 25 minutes. The input archive excludes the earlier 8,192 originals, the entire previous confirmation sampling prefix, and archive memberships.

## Testing both-source necessity and receiver orientation · 30 November 2026

The registered search and neural two-source gates missed. The latter had 2 strict cases instead of 10, of which just one received a correct provisional digit from each source. A post-result independent reviewer checked both individual counterfactuals, observed that the more useful original-recipient policy sent only B's selected digits, and recommended comparing that policy against the trained gate. Oracle cleaning triggered the conditional training protocol, with 401 exact versus 316 sparse. A 640-parent logistic fit with 128 disjoint calibration parents reached 326/512, only one strict case and 349/512 after accepting valid raw endpoints (identical to unfiltered joint). Unfiltered B-only reached 365/512 and raw-first B-only 368.

On the independently certified 384 previously unscored originals at 42441a3, rotating the receiver reversed the winning donor. Other-source minus own-source exact averaged +6.38 points (95% paired parent interval +3.91 to +8.72), clearing the registered orientation test. Among 141 double-wrong originals this difference was +0.35 points. A sparse message from another wrong trajectory nevertheless recovered 26 in either recipient versus empty 5/10. The selection uses both sources and ties favor A. The two orientations share parents. Sending both provisional sets remains inferior to the stronger one-sided control here. No data from the sealed holdout entered any scoring.

## Capability results verified and cycle closed · 1 December 2026

The two original 25-minute comparisons reached 448/512 reported progress and timed out without a complete ledger. All four replacement jobs completed and the collector verified each report against its remote SHA-256. In manifest order, InfiLoop solved 504/512 (jobs 8992518 and 8992521, 578 and 1,075 seconds). FPRM solved 468/512 (8992522 and 8992523, 846 and 778 seconds), or 388 by 750 ms. Gzipped combined results include separate metadata and original digests for both shards. The cycle used 6,918 allocated single-GH200 seconds including both timed-out attempts; 8,747 seconds project-wide including earlier studies. The maximum job wall limit was 75 minutes and at most five jobs were outstanding. Every submitted job is accounted for. No additional GPU run is pending.

On the 384 fresh puzzles, 48 of the 49 net orientation-level extra solves came from 95 puzzles where exactly one raw view already had a valid answer. Verify both raw candidates first; for unresolved boards, retain a one-sided temporary write as a comparator. Close the current two-source synthesis and confidence-filter scale-up proposals at their registered gates.

## 1 December · jointly trained intermediate communication

The controlled 8-way composition task and disambiguated sender transplants reached 2,048/2,048 for each of three fits. On full-input held-out Sudoku, communication versus matched serial was −0.69 percentage points (parent bootstrap 95% interval −1.82 to +0.43). Unrelated donors preserved every exact outcome. On Kruskal mazes the contrast was +0.91 points (−1.43 to +3.26). Neither natural-task result met the registered gate. The new native model, protocols, per-parent evidence, and timing records are under experiments/parallel_hypotheses_learned. A separately registered Sudoku follow-up moves the fork earlier, learns per-site evidence routing and adapts the full recurrent core. It uses fresh boards from the same families.

## 1 December · full recurrent adaptation and fresh latency confirmation

Close the two-private-role, one-exchange, endpoint-supervised configuration. The fresh held-out Sudoku study trained 5,418,818 communicating parameters and obtained 239/235/241 vs 252/267/261 for equal-work serial and 266/384 for frozen ten. Peer-minus-serial was −5.64 points (parent interval −8.33 to −3.12). Aligned-minus-donor was −0.09 points. An exploratory timing signal motivated a third disjoint parent sample with frozen weights. The registered wall-time-interpolated gain was +1.67 points (−1.06 to +4.36). Self-substitution improved all three seeds on that held-out sample. A calibration-only StableMax loss check found mixed effects. Use the updated notebook, strong-results, the two fresh data manifests, latency-confirmation.md and cluster-ledger.json to resume. No further runs are required by these protocols.

## 2 December · discovering complementary operations on shared inputs

Completed the registered forward-only soft-read diagnostic, bounded forward/inverse neural fits, exact latent credit and equal-label controls, discrete library search, and the inferred-class training comparison. No GPU jobs. Research code, protocols, per-query records and split-specific results are in experiments/shared_operations. Discrete global search found two zero-error role permutations and passed all 12,288 ordinary and single-message transplant tests on each of two partitions. No neural training condition reached the prespecified causal gate across seeds. A replay of grouped-target fits found one reader encoded operand A perfectly in four of six fits, while operand B could be decoded from its partner with only 34–36% accuracy under the best symbol relabeling. Close these learning rules. Any new training proposal should explain how it will recover the second factor and preserve the first.

## 2 December · independent critique, second-reader training and adaptive-query feasibility

The frozen-reader experiment replayed all six grouped fits exactly. Four starters were perfect on the first operand in calibration and holdout. Collision training then reached 28.92–33.49% ordinary exact and 29.32–33.53% on cross-context second-reader swaps. Its matched endpoint control reached 32.75–33.20% exact. No fit passed. The critic's conditional-code counterexample was exactly correct on all ordinary and same-first-context swaps and 0/12,288 on crossed-first-context swaps in each partition. Close this learning rule.

The critic proposed adaptive evidence selection as a direct test of maintaining competing worlds. Of 256 unused originals, 17 yielded four certified Sudoku completions under the fixed schedule. An optimal fixed pair, greedy adaptive policy and optimal adaptive tree each identified all worlds on all eligible parents. The registered headroom gate failed, so there is no learned fit. See the [critique](critic-2026-12-02.md), [frozen-reader comparison](../../experiments/shared_operations/collision-results/summary.json) and [feasibility record](../../experiments/adaptive_clues/feasibility.json). The next candidate is a CPU task-and-probe audit using existing executable programs. No GPUs were used.

## 2 December · Karel adaptive-probe feasibility

All 1,536 stored examples replayed on the pinned published emulator. The 256-task cohort came from a hash-pinned validation mirror. The original archive endpoints were inaccessible. The disjoint program bank yielded at least one consistent proposal on 81 parents. Demonstration-guided single AST edits raised this to 140. In the expanded blind pool, 38 full-grid and 39 pose parents had reference signature coverage and at least four distinct behaviors. Adaptive planning beat the optimal fixed pair in expectation on 2 and 4 of those parents respectively. Mean gains were +0.39 and +0.45 points, below the registered 5-point gate. On the 140 parents with proposals, actual final-grid exact was 111/140 (grid) and 109/140 (pose) for both adaptive and fixed. Goal-directed greedy gave 112/140 and 109/140. The independent reviewer identified an early-stop inconsistency on unrepresented replies. Both comparisons were rerun with the same two-query budget, a goal-directed greedy rival, and probe-pool checks. Close these Karel interfaces as a basis for policy training. No GPU compute. See [protocols, results and commands](../../experiments/adaptive_karel/README.md).

## 2 December · three-round research direction review

The independent critic and literature reviewer evaluated a full-input program repair pilot, proof by cases and a new active-acquisition domain. Prioritize bounded Karel repair from complementary failed candidates. The distinctive comparison uses the same fragment pool and execution budget, with donor behavior alignment, recipient-context execution and donor-label controls. Require at least 20 eligible parents and +5 points on all-parent robust exact with a positive paired lower bound. Fewer than 13 recoverable misses in the frozen edit pool rules out the performance gate. The split preflight found 256 unscored outcome records and 1,102 topology-disjoint source programs. No policy fit or repair experiment has run. See the [decision and adversarial review](direction-review-2026-12-02.md).

## 2 December · full-input Karel repair closed

The CPU audit evaluated 256 formerly input-only parents and a topology-disjoint proposal bank. Seventy-eight had eligible complementary pairs and 163 had enough valid hidden probes. On archived sixth-grid exact, local repair solved 94, same-context repair 91, aligned donor traces 90, and unedited selection 72. On all-parent robust exact the counts were 14, 14, 12 and 5. A trace permutation altered some edit scores on 10 parents and changed no selected program. There were zero strict donor-rescue cases. The post-selection oracle could solve 23 from the same affordable edit pool, at most nine more than the strongest cheaper control. Nine falls below the minimum 13 for the registered five-point gate. Close this one-edit family without learned training. See [registered protocol and replay command](../../experiments/karel_repair/README.md).
