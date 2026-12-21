# Stress tests for the parallel hypothesis study

Read the [findings and limits](OUTCOMES.md), [interactive results](../../docs/parallel_hypotheses/results.html#robustness) and the [frozen six-comparison plan](PLAN.md). The pre-run commit c66552e includes the plan and the manifests checked inside the Slurm jobs. Each manifest carries the plan with SHA-256 `31927fea4fc7a61ad63a0174cef2e418164de6fb574a2d9f531b52ee66ceceef`. The time of the local freeze precedes the first inference. This is an internal registration.

## Which numbers go where?

* The previous [official scoreboard](../official_eval/README.md) contains our full-file measurements. Its [rating analysis](evidence/subgroups.json) is retrospective and uses the original correctness vectors. The 32,768-board replication uses a subset of those puzzles with new draws and additional controls. Comparing these two scores as if they were independent replications would overstate the evidence.
* The new Sudoku cohort is intentionally enriched for puzzles that stall under simple deductions. We selected it without the TRM checkpoint. It measures the fixed mixture defined in the protocol, with no claim that its success rates estimate those on Sudoku-Extreme.
* The 3,072 natural layouts are the primary Maze cohort. The paired 1,024 single-route layouts are a topology stress test. The changes include walls and paths beyond the one preserved solution. A difference between the two cohorts cannot identify the effect of removing ties. Compare the within-pair changes in selector advantage.
* The reader uses additional training and the two-view policy uses Sudoku symmetries. Positive results establish neither information exchange nor domain-independent learning. Reader benefits are conditional on the two solver and reader fits. All Sudoku comparisons use the same reproduction checkpoint.

## Reproduction

Use the [original experiment assets](../replication/README.md) and [official checkpoint and CSV setup](../official_eval/README.md). Run from the repository root with `PYTHONPATH=.:scripts`. Keep private inputs, per-board arrays, raw job folders and temporary directories outside the checkout. The commands below assume `WORK` is a new private study folder, `PUBLIC` is the prior evaluation root with test.csv and sudoku/jobs, and `PRIVATE` contains the Maze exclusions listed in [maze_input.json](evidence/maze_input.json). Use the same enumerator, six earlier world files, matched archive, prefix and extra slice as in the replication study. `OLD` is that study's generated Sudoku NPZ. The protected holdout supplies exclusion IDs only.

```bash
src=experiments/robustness
cp "$src/robust.cpp" "$WORK/robust.cpp"
c++ -O3 -std=c++17 -pthread "$WORK/robust.cpp" -o "$WORK/new-sudoku"
"$WORK/new-sudoku" 32768 32768 4 > "$WORK/boards"
python -m experiments.robustness.cohort --private "$WORLDS" --matched "$MATCHED" \
  --enumerator "$ENUMERATOR" --prefix "$PREFIX" --extra "$EXTRA" --dir "$WORK" \
  --public "$PUBLIC/test.csv" --old "$OLD"
python -m experiments.robustness.audit_strata "$WORK" "$PUBLIC/test.csv" "$ENUMERATOR"
python -m experiments.robustness.maze_generate "$WORK/challenge" --root "$PRIVATE"
python -m experiments.robustness.maze_stage "$WORK/mz1" "$WORK/challenge"
python -m experiments.robustness.sudoku_stage "$WORK/sd1"
```

The second Sudoku implementation recomputes singles by set intersections on individual boards. It checks all 65,536 certificates again and requires the same final order. The public duplicate audit handles digit permutations and identical clue masks. It does not check all geometric transformations. Run regeneration in a disposable checkout, since the cohort and analysis commands write their aggregate JSON files under evidence. Identical manifests are required for an exact replay. A different toolchain can change serialization, so diagnose differences before reusing a digest.

### Isambard

The two private task roots are named maze and sudoku. Copy their frozen data and reader directories from the official study, along with Sudoku's official.csv. Put the new stress.npz in the Sudoku root. Copy the two staged directories to maze/src/mz1 and sudoku/src/sd1, and create empty jobs directories. Verify the manifests against [Maze](evidence/maze_stage.sha256) and [Sudoku](evidence/sudoku_stage.sha256). Export PH_SIF as the original PyTorch 25.05 Apptainer image. Run the following sequentially from the parent of the two task roots, with one issuer and an initially clear queue. Each queue call checks every pending and running job of the user.

```bash
(cd maze && bash src/mz1/queue.sh maze mz1 0)
(cd sudoku && bash src/sd1/queue.sh fresh sd1 0)
for i in 0 1 2; do (cd sudoku && bash src/sd1/queue.sh official sd1 "$i"); done
```

Each job reserves one GH200 for at most 240 minutes. [The job ledger](evidence/jobs.json) identifies the original runs. For a new campaign, specify the replacement IDs in the analysis entry point in a separate checkout. The manifest guard rejects changes to the code, frozen decisions or inputs. No job changes the trained weights.

### Verification and analysis

Mirror the completed job directories to the corresponding private paths under WORK. Include receipts.sha256 and all its listed files, plus predictions.npz for Sudoku and private.npz for Maze. Query Slurm accounting for the five main jobs and the two follow-ups, recording states, start times, elapsed seconds, limits, end times and exit codes. Record the UTC time of the check. The HTML builder cross-checks the job IDs and only presents results for complete verified groups.

```bash
python -m experiments.robustness.subgroups "$PUBLIC/test.csv" "$PUBLIC/sudoku/jobs"
for sample in fresh official maze; do
  python -m experiments.robustness.analyze "$sample" "$WORK" "$PUBLIC"
done
python -m experiments.robustness.influence "$WORK"
python -m pytest -q experiments/robustness experiments/official_eval experiments/submission/atlas
python -m experiments.submission.atlas.build --stamp '2026-12-21 08:13'
```

The stamp refers to the earlier training accounts. The scoreboard and stress tests have their own dated receipts. Prediction files remain private. Under each policy, correctness counts are pooled across deployments only for presentation. The bootstrap first averages their paired differences per batch. For randomized Sudoku comparisons with a fixed arm, each draw is paired to the same fixed outcome. The denominator for gains and losses is the total number of paired decisions. The rate and cost describe one deployment. The same board never contributes as three independent puzzles.

A constant batch difference produces no interval. For Sudoku the analysis additionally checks the deterministic policies against their earlier public outcomes after restoring row order. For Maze the GPU program checks exact grid and energy identity before it accepts a batch. A separate CPU graph scorer checks every returned answer and every candidate in the full archive. Reading accuracy and candidate availability separately distinguishes the cost of selecting the wrong grid from the absence of a good grid.

## Secondary digit-content experiment

We fixed the [secondary protocol](CONTENT.md) after seeing the public subset results. The two jobs entered the queue after all three public shards finished. Both new tasks use a two-hour limit on one GPU. They reuse the exact study cohorts. The original six decisions are unaffected.

```bash
python -m experiments.robustness.content_stage "$WORK/ct1"
# After copying the package to the Isambard Sudoku root under src/ct1
(cd sudoku && bash src/ct1/queue.sh fresh ct1 0)
(cd sudoku && bash src/ct1/queue.sh official ct1 0)
# Back in the checkout, after retrieving the same artifacts as for Sudoku above
for sample in fresh official; do
  python -m experiments.robustness.analyze_content "$sample" "$WORK" "$PUBLIC"
done
```

[The follow-up manifest](evidence/content_stage.sha256) includes both protocols, the original solver and the experiment's separate entry point. Jobs 9765916 and 9765919 correspond to fresh and public inputs. For both, recompute candidate validity and require the four common readings per deployment to match exactly. The ordinary child must also agree with the corresponding recorded round-11 reading. Only the six-grid policies return a scored prediction. Hindsight bounds in [oracle.py](oracle.py) use exactly the aligned candidates in a single deployment and can never be used by a deployed policy.
