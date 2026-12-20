# Which wrong answers are worth revisiting?

The [reader's notebook, pages 13–14](../../docs/parallel_hypotheses/notebook.pdf) explains the models. The [live transfer](../live_budget/OUTCOMES.md) separates fixing a single guess from fixing a whole search. The [paper](../submission/paper.pdf) reports results and limitations. The [ledger](evidence/budget.json) includes the parent campaign and its replications from 20 December.

| Question | Strong comparison | What would change the interpretation? |
|---|---|---|
| Can extra depth help an unsolved maze? | [Keep the first eight answers](late.py) and compare later ones with eight fresh starts | On the release, extending through 168 rescued two of 222 failed sets and restarting rescued 54. On the continued models both strategies recovered cases the other missed. Checkpoints use different random streams. |
| Is the reader just counting symbols? | [Match supervision, draws and schedule](../reader_challenge/PLAN.md) for scalars, histograms, learned patches and retrained ablations | A tie with a shallow control weakens an architectural claim. Reusing the earlier 16,384 Maze panels makes this a diagnostic. |
| Is the Sudoku gain from picking an uncertain site? | [Change only the site](../branch_controls/PLAN.md) and compare with extra serial readings, alternating digits and two transformed views | To claim a site advantage, beat random blanks and serial revision on a fresh two-stratum sample. An equivalent view uses Sudoku symmetry knowledge. |
| Can earlier mistakes help a new attempt? | [Change a starting state](../paired_generation/LOCK.md), then independently [let the new attempt accept or decline a temporary hint](../recovery_generator/LOCK.md) | Require improvements over a trained private model, a single history and ordinary search. Count solver computation and actual time, including simultaneous starts. |
| Does the reader work with another model family? | [Apply the EBR reader with no energy input to FPRM](../family_transfer/PLAN.md) | Fix all weights, horizon and selection rules before fresh scoring. This is cross-model transfer on one domain. |

## Why a second generator?

The first two completed training fits at seed 17 used the same initial architecture, draw schedule and number of updates. Across 128,000 individual opportunities to replace an edited attempt with its untouched counterpart in the paired fit, only 5.61% changed any component of the reward enough to change total utility. The mean entropy of the four-way decision over the final quarter was 1.366 nats, close to the uniform value of 1.386. This is consistent with weak differentiation among actions. It cannot tell us whether the proposed changes were alike or the chooser failed to predict the better one.

On 256 diagnostic layouts, the original four attempts already contained a correct answer on 249. With four ordinary restarts the reader solved 252. Four learned attempts gave 250 using two histories and 251 using one. These are development counts. Training oversamples instances where all original attempts failed. Only the [fresh test](../paired_generation/evidence/fresh.json) estimates the first design's benefit under the target distribution. See [training receipts](../paired_generation/evidence/training.json).

For the second generator an attempt can keep its original trajectory, or take one of two temporary modifications after six steps. Training scores all 81 combinations. This is an exact expectation over a small action set at the observed noise. Continuous proposals receive a separate differentiable loss. Neither the discrete site choice nor the greedy deployment accuracy is differentiated exactly. The stronger alternative is a model of equal size using only its own first six steps. It can start at the same time as the original attempts. If extra correct answers appear only with hindsight, investigate the choice rule. If even hindsight has little advantage against equal-count random starts, revisit the proposals.

## Data and reproduction

Use the original [campaign data and environment](../decision_campaign/README.md). Place private files outside the checkout. The Maze generator, independent validators and solver scoring are unchanged. The new audits exclude all earlier training, development and test layouts by wall mask, including official rows. The [temporary-hint split](../recovery_generator/evidence/fresh.json) excludes 218,136 wall masks. The [FPRM split](../family_transfer/evidence/fresh.json) excludes another 16,384. No official benchmark result follows from these generated puzzles.

```bash
mkdir -p "$PRIVATE/replication"
out="$PRIVATE/replication"
c++ -O3 -std=c++17 -pthread experiments/maze_transfer/generate.cpp -o "$out/mazegen"
"$out/mazegen" 8054631 16384 4 > "$out/test.csv"
"$out/mazegen" 8055631 8192 4 > "$out/family.csv"
prior=(--exclude decision/test.csv experiments/live_budget/evidence/fresh.json
       --exclude decision/generation.csv experiments/paired_generation/evidence/fresh.json
       --exclude decision/value.csv experiments/marginal_value/evidence/fresh.json)
python -m experiments.decision_campaign.data "$PRIVATE" "$out/test.csv" 8054631 16384 "$out/new.json" "${prior[@]}"
python -m experiments.decision_campaign.data "$PRIVATE" "$out/family.csv" 8055631 8192 "$out/family.json" "${prior[@]}" --exclude replication/test.csv "$out/new.json"
c++ -O3 -std=c++17 -pthread experiments/replication/generate.cpp -o "$out/new-sudoku"
"$out/new-sudoku" 8192 32768 4 > "$out/boards"
python -m experiments.replication.inputs --private "$WORLDS" --matched "$MATCHED" --enumerator "$ENUMERATOR" --prefix "$PREFIX" --extra "$EXTRA" --dir "$out"
```

Sudoku uses the same archived prefix, second slice, matched cohort, world files and enumerator as the [prior Sudoku reader](../grid_reader/PLAN.md) and [input audit](../dual_retry/REPRODUCE.md). The last command rewrites the public cohort receipt and anonymized metadata. Use a disposable checkout for regeneration. Each source row has a deterministic random stream. A separate enumerator certifies uniqueness on all 40,960 candidates. Retain all 8,192 with 26 clues and the 8,192 most expensive among 32,768 with 24 clues, breaking ties by puzzle digest. Median enumeration counts were 240 and 1,607. The [cohort audit](../branch_controls/cohort.json) checks exact IDs and digit relabeling where old grids are available. The sealed data remain excluded by identifier. Full symmetry disjointness and checkpoint provenance beyond available files are unknown.

## Launch and audit

Create staged directories with `python -m experiments.replication.stage MODE OUT`, using a new OUT each time. Copy the contents to the corresponding private Isambard root under `src/TAG`. Compare the staged `hashes.txt` to the [package records](packages). Make sibling `jobs/` and `src/` directories and export PH_SIF as in the earlier campaign. Use a single submission process from each named root. The submitters count all pending and running jobs immediately before each launch. Every reservation uses one GPU with a ceiling of nine hours here.

* **replication / repeat1** uses `ph-replication-72492d7`. Keep training and scoring mounts separate. Both have the four frozen private readers in readers/9682669. Their checksums go in readers.sha256. Training includes bank/9673365 with bank.sha256. Scoring includes test.csv and shards/{9685004,9685343,9685349,9685353} with source.sha256. Set SUDOKU to the separate root containing data/{fresh.npz,train.npz,all_config.yaml,step_16275,source.sha256}. Run `bash src/repeat1/submit.sh repeat1 360 both`. Job 9712073 trains, scores and runs Sudoku in separate processes. Raw choices remain private. Recover each independent result only after its own validation.
* **recovery / recover1** uses `ph-recovery-72492d7`. Point PG at the earlier training root with no test file. Run `bash src/recover1/submit.sh recover1 30 audit SEED CACHE` with 17/9702898 or 53/9702899. Require the device audit and an acceptable runtime estimate before `bash src/recover1/submit.sh recover1 MINUTES train SEED CACHE AUDIT ARM` for paired, private and single. Each job trains one final EMA.
* **measure / measure1** uses `ph-recovery-test-72492d7`. Copy the earlier independent evaluation assets, replacing test.csv with the new 16,384 rows and regenerating the manifest. No training data. Set TRAIN_ROOT to the recovery root. After all relevant fits finish use `bash src/measure1/evaluate.sh measure1 SEED PART PAIRED SINGLE PRIVATE` with first or last and the three corresponding training job IDs.
* **family** uses `ph-family-72492d7` with the native FPRM weights and package. Stage with `--external` pointing to the pinned EBR grader tree. Keep the new test CSV outside the development mount. FIT points at the completed challenge training folder. Use the independent [transfer protocol](../family_transfer/PLAN.md) and check the measured wall time from development first.

For the initial generation jobs use `python -m experiments.paired_generation.training --out /tmp/fit.json`. Add `--partial` only for an explicitly incomplete ledger. Regenerate the late-solution analysis with `python -m experiments.replication.late --out /tmp/late.json` and the allocation audit with `python -m experiments.replication.accounting --out /tmp/budget.json`. The latter sums spent seconds and outstanding reservations independently. An open reservation bounds future use.
