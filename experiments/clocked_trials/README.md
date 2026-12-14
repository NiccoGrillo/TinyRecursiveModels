# Which alternative deserves the next step?

Full-input Sudoku experiments, 14 December 2026. See the [living notebook](../../docs/parallel_hypotheses/notebook.pdf) and [branch decisions](../../docs/parallel_hypotheses/STATUS.md). The [protocol](PROTOCOL.md) was locked in [ca04c19](https://github.com/NiccoGrillo/TinyRecursiveModels/tree/ca04c1975fbe595d86737844b20a100759c51f9f/experiments/clocked_trials). The [extension](STRESS.md) followed review of the registered results on these same inputs. Its tests are exploratory.

## Registered comparison

Use the full public MLP TRM at step 16,275 with its BF16 recurrence. A macro has 18 low and 3 high updates, each applying the same two blocks. No new weights, optimizer updates, puzzle relations, correctness checker or withheld clues. Gated Answer Resampling (GAR) uses a native sixteen-step pass and only retries rejected answers. See [the source audit](restart_sources.md) for the paper, code paths and evaluation differences.

Each of 64 pools contains 64 fresh original boards. Exact means agreement at all 81 positions. Restart columns average seeds 0, 1, 2 within pool. Intervals use 10,000 paired ordinary bootstrap resamples of the 64 pools at seed 14126. This captures variation across pools at the observed seeds and hardware runs. It cannot characterize training-seed or machine variation. See the [complete report](evidence/report.json).

| Result delivered by 1,600 ms | Exact per 4,096 | Mean steps delivered / through next action | Maximum steps on one board | Mean batched calls | Median / p95 delivery, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Packed pair | 3,947 | 17.22 / 17.37 | 172 | 82.75 | 1,583 / 1,595 |
| Packed alternating single | 3,936 | 17.46 / 17.62 | 166 | 81.81 | 1,584 / 1,599 |
| Adaptive serial | 3,765 | 14.85 / 14.94 | 89 | 86.27 | 1,592 / 1,599 |
| Sequential GAR | 3,836 / 3,824 / 3,840 | 22.16 / 23.15 | 80 | 79.58 | 1,459 / 1,496 |
| Wide GAR, two waves | 3,957 / 3,952 / 3,953 | 39.29 / 39.29 | 272 | 47.08 | 1,019 / 1,141 |

**The primary deadline claim fails.** Pairs minus wide GAR yielded 57/67, 52/57 and 58/64 gains/losses. The difference is −0.17 percentage points [−0.63,+0.28]. The interval permits an advantage either way. The other comparisons gave +2.78 points [2.29,3.26] over sequential GAR, +4.44 [3.78,5.13] over serial and +0.27 [−0.17,+0.68] over the single. Other deadlines are diagnostics. At 800, 1,200 and 2,000 ms the sign against wide GAR is respectively positive, negative and positive.

**Delivery and total work.** [The clock](clock.py) starts after synchronization before device transfer, includes proposal, draws, scoring, scheduling, compaction, readout and synchronization through a full 64-grid host snapshot. No pool missed all snapshots. A later action that crossed the deadline cannot earn credit. Pairs had 58 such pools out of 64 with up to 34.4 ms overrun, wide GAR none of 192. Maximum physical widths through eligible delivery were 75 for packed pair and 128 for wide GAR. All issued actions including later diagnostic snapshots are in the raw files. The reported totals for each deadline distinguish the work through the eligible answer and through the first late action. Final allocated cost includes setup, warm-up, later deadlines and the counterfactual evaluation. Latency is hardware- and implementation-specific. All policies were warmed up on disjoint calibration data and order was permuted in each pool.

At completion, ordinary sequential GAR averaged 3,945.7 (3,951 / 3,933 / 3,953), 30.69 steps per puzzle, 4,813 ms median per pool. The initial gate accepted 3,531 correct and one incorrect, rejecting 564 incorrect and zero correct. The native wrapper solved 3,531 at 336 ms. Wide and sequential GAR use the same random draws indexed by original row and wave position. At equal retry caps 54, 55 and 42 final exact indicators differed across widths. A batching change can alter the BF16 path. All four initial checks reproduced unperturbed grids and halt logits against the actual wrapper, and checked that a restart only changed high vectors at blanks with maximum relative norm error below 0.00048.

| Complete policy at 1,024 macros per pool | Exact per 4,096 | Mean work | Maximum per board | Mean batched calls | Median / p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Repeated pair | 3,883 | 14.45 | 126 | 79.78 | 1,482 / 1,793 |
| Alternating single | 3,890 | 14.44 | 126 | 106.81 | 2,057 / 2,355 |
| Adaptive serial | 3,760 | 14.96 | 126 | 98.30 | 1,794 / 2,362 |
| Pooled GAR | 3,824 / 3,821 / 3,834 | 14.84 | 112 | 92.00 | 1,704 / 2,036 |
| Native wrapper | 3,531 | 16.00 | 16 | 16.00 | 336 / 338 |

**The shared work ceiling result passes.** Pair versus per-step serial gave 145 gains and 22 losses, +3.00 points [2.37,3.66]. Pair versus pooled GAR gave 113/54, 118/56, 110/61 and +1.38 [0.82,1.94]. Pair versus single gave 38/45, −0.17 [−0.63,+0.29]. In a descriptive intersection of both caps, the work-limited pair delivered 3,882 by 1,600 ms versus 3,816.3 for pooled GAR. The pooled adaptation changes the initial exit and buys complete reset blocks of sixteen with saved work. Its native reader uses a halt logit. The trial policy keeps the whole grid with the largest mean winning digit mass on original blanks after step six, ties earlier. These are comparisons of full policies.

**Different schedules.** In [the trial implementation](trial.py) the deadline-only policy executes a parent and two trial copies together for two steps, counts ordinary parent answers and released trial answers, then advances the surviving parent another two steps. The work-limited policy pays for the pair first, can retire immediately and otherwise advances the parent by four. A single alternates leader and runner-up every two parent steps. Each trial copies both recurrent states and changes only the supplied symbol at the blank with smallest top-two margin for one macro. Its second macro sees the original puzzle. Copies never write to the parent's recurrent state. Only the location rule below carries a message. The rank criterion uses the nine digit masses, with StableMax normalized over all eleven classes. The returned grid takes the argmax over all eleven. Stability at step six requires agreement at every blank with step four and minimum winning mass above 0.90. Later retirement uses saved mean at least 0.98.

## Can one trial direct the next?

After a released pair, save half the sum of absolute differences in digit masses at each location. At the next fork, exclude the last site and choose the largest response among the four smallest current margins. In a live full run this solved 3,893 versus 3,898 with the parent's own two-step probability motion, 3,882 with permuted location ranks and 3,880 with only the exclusion. The response differences were −0.12 [−0.68,+0.44], +0.27 [−0.22,+0.76] and +0.32 [−0.17,+0.81] percentage points. All intervals cross zero.

The [common-fork intervention](common.py) fixes the parent, prior candidates, history and physical shape. Of 588 funded at fixed width, 582 never showed an exact grid from step six through the first trials and step ten. This is a label-defined diagnostic only. The response rule chose a different site from motion 423 times, gained 35 and lost 47. Its 78 immediate solves compare with 90 by motion and 88.17 in expectation after permuting ranks among those eligible within pool. Using all funded decisions to set shuffle frequencies gives 87.77. Both comparisons fail. The four constant ranks would yield 81, 96, 94, 88. On original `763509581527f61a`, the four choices gave 47, 57, 47, 81 correct cells. Response chose the first. Motion chose the fourth. In the separate live schedule, response finished with 47 after 106 steps, while plain repetition solved in 34. Close this message rule.

A critic found that compact execution funded 583 second decisions, sharing 559 with the fixed-width audit. Only 30 of the 223 puzzles admitting an immediate success at fixed width were missed by the live repeated pair. Only 17 were missed by both live pair and single. These are retrospective overlaps. They provide no estimate of a new policy's deployment effect. The shared-history intervention alone cannot attribute a complete live trajectory to a single choice.

## Post hoc challenge on the same originals

Two independent critics proposed stronger controls. The [follow-up protocol](STRESS.md) and [full numerical report](evidence/stress-report.json) test which intervention to make and how much the sixteen-retry limit mattered. These are exploratory findings on the original 64 pools. All controls use the same positions and number of copies at the first trial. Later funding, active batch shape and choices can change.

| Temporary intervention | Exact after first paid pair, of 867 | Final exact, of 4,096 | Mean active work | Top two minus final score, pp |
| --- | ---: | ---: | ---: | ---: |
| Leading and runner-up | 197 | 3,883 | 14.45 | — |
| Two distinct lower-ranked digits | 145 / 153 / 158 | 3,809 / 3,826 / 3,808 | 14.96 | +1.68 [1.14,2.21] |
| Randomly sign-flipped input changes | 127 / 122 / 124 | 3,719 / 3,711 / 3,721 | 15.36 | +4.05 [3.40,4.71] |
| Random answer direction at the pivot | 131 / 135 / 131 | 3,730 / 3,743 / 3,733 | 15.27 | +3.61 [2.99,4.22] |

The [intervention code](match.py) uses the identical work scheduler, reader and compact two-lane shape rule. An independent implementation of the reference pair reproduced correct-cell counts, recurrent depths, work and call counts exactly. The signed control preserves displacement geometry around the blank before casting. The maximum measured relative error in lengths or separation was 0.000785 after casting. It can change alignment and absolute injection norms. The high-state control preserves that vector's norm (maximum error 0.000574), while leaving the low state and all other vectors alone. It uses a different channel. The lower-seven control uses precisely the same input operation as the top two.

Of 1,100 eligible for a first pair, 867 had an incorrect saved answer at six. On those common parents the top two gained 5.19 percentage points [2.76,7.70] over the lower seven immediately, with 112/60, 108/64, 102/63 gains/losses. The full-policy gains/losses were 102/28, 93/36, 109/34. Of 304 winning comparisons across seeds, 39 ended with an answer saved from the first pair, 255 from a later pair and ten from the ordinary path. These counts repeat some puzzles. Against adaptive serial, even the lower seven gained 1.33 points [0.81,1.84]. Signed displacements lost 1.05 and local resets lost 0.60 points. The rank effect survives these controls. Simply having the right answer in the top two more often remains a competing explanation.

**Recovery after an incorrect intervention.** On 107 of the 197 first-pair successes, at least one lower-ranked draw also returned an exact answer after its first pair, and 73 succeeded across all three lower-ranked draws. These started from the same incorrect parent and intervened on the same blank with disjoint sets of digits. At most one set contained the correct digit. Therefore on at least 107 puzzles one exact released grid necessarily followed a wrong temporary digit. This post hoc bound identifies recovery. It says nothing about whether an undisturbed solver also succeeds. For example, original `2c7fe2cea098342d` started at 79 correct cells and all four policies saved an exact trial at ten charged steps. Conversely, on `bd161b720691c5f4` every lower-ranked run solved at ten while the top two ended at 39 correct after 82.

**A stronger restart baseline.** In [the repeated race](stress.py) the first two waves reproduced every original capped correct-cell count and charge, and all 192 returned by 1,257 ms. Allowing up to four waves of eight raised the three scores to 3,979 / 3,978 / 3,986. Gains against the earlier cap were 22 / 26 / 33 with zero losses. The paired rerun reached 3,947 again with one gain and one loss from the earlier timed result. Relative to extended restarts it gained 43 / 36 / 42 and lost 75 / 67 / 81 for −0.83 points [−1.26,−0.42]. Mean delivered work was 17.19 vs 44.58. Including the first late action gives 17.32 vs 46.57. Deadline crossings occurred in 58/64 and 86/192 calls with maximum overruns 37.3 and 228.9 ms. This result measures which full answers were available on time. It does not impose instantaneous stopping of all hardware activity.

**Resources and decision.** The two waves allocated 2,786 + 1,488 = 4,274 GPU-seconds (1.187 GPU-hours) on Isambard, peak four concurrent jobs. Each used a single NVIDIA GH200 120 GB, PyTorch 2.8.0a0+5228986c39.nv25.05. Two extension jobs shared a host, each with a separate GPU. Peak allocated CUDA tensor memory was 483 MiB across the studies. Keep the work and ranking findings distinct from evidence of communication. The next comparison needs to separate true-digit inclusion from effects on other positions and compare a learned joint reader to equally informed independent scores.

## Recheck the results

Use the repository root and an environment with NumPy. The tests import the project dependencies including PyTorch but use synthetic tensors only. No weights or puzzle files are needed for reporting.

```bash
export PYTHONPATH=.:scripts
python -m pytest -q experiments/clocked_trials experiments/adaptive_depth
python -m experiments.clocked_trials.report
python -m experiments.clocked_trials.plots
python -m experiments.clocked_trials.stress_report
```

[report.py](report.py) verifies the four recorded shards, source and manifest hashes, membership, cumulative step counts, shapes and eligibility. The compressed records contain ordered IDs, per-row correct-cell counts, charges, host delivery times, cumulative call counts, initial gate decisions, and the four intervention outcomes. Only metric snapshots relevant to the registered deadlines and final return are retained. The value 81 means exact. The optional key `posthoc` identifies further scope checks. [stress_report.py](stress_report.py) checks the extension against both the work reference and the two-wave result. Each extension record also saves first-pair and starting counts, parent depth, offers and saved indices. For the work policy a saved index up to 120 is the parent depth offset after six, otherwise subtract 121 and divide by six for the trial round with remainder 0 or 1 for the copy.

## Reproduce the GPU runs

All new model execution belongs on Isambard via `u6aag.aip2.isambard`. Four one-GPU tasks per wave, each handling 16 pools of 64 in the documented order. Do not mix regenerated timings into the evidence. The first wave used the code in ca04c19. The second used the identical base plus the five files STRESS.md, match.py, stress.py, stress.slurm and test_match.py in this directory. The [first ledger](evidence/cluster.json) and [extension ledger](evidence/stress-cluster.json) bind packages and outputs to Slurm job IDs, unique storage paths, SHA-256 digests, allocation and timings. Source packages included the repository Python modules. Use a new private scratch checkout, read-only model inputs and an empty output directory. Set `PH_REPO` to that checkout, `PH_DATA` to the absolute protected data root, `PH_OUT` to the output directory and `PH_SIF` to the PyTorch 25.05 image on scratch. Export all four variables.

[Input lineage](cohort.py) uses the [pinned source and certifier](../conditional_response/README.md), the [earlier membership and exclusion files](../adaptive_depth/README.md) and [checkpoint record](../anchor_revision/README.md). The [manifest](cohort.json) records memberships and digests, including the previous depth cohorts. Certification occurs during data preparation. No solution or solving rule reaches the inference or timing code. The original 896-board holdout remains sealed. Exclusions use known original IDs. Unknown public checkpoint training overlap and arbitrary puzzle symmetries remain possible. These results establish neither a leaderboard ranking nor transfer to Maze.

In a disposable checkout, prepare the protected data with the same membership inputs. Verify the archive against the published manifest before use. The data root holds `ph8-sudoku.npz` for calibration, `ph-synth-13dec/step_16275`, `ph-synth-13dec/all_config.yaml` and `ph-clock-14dec/assessment.npz`. No protected grids, answers or weights are included in Git.

```bash
export PYTHONPATH=.:scripts
python -m experiments.clocked_trials.cohort --private "$PRIVATE" --matched "$MATCHED" \
  --enumerator "$ENUMERATOR" --out "$STAGING/assessment.npz"
echo "54660b07b9a998b63ceb185ae240068740eb08017ee1414d3406f3d9065acf6d  $STAGING/assessment.npz" | sha256sum --check
```

After staging, use the matching code and script for each wave. Check all user jobs before each submission. The authorization is at most five outstanding jobs and approval for any individual request above ten hours, with no cumulative cap.

```bash
submit_clock_study() {
  local jobs
  jobs="$(squeue --me --all -h -r)" || return 1
  test "$(printf '%s\n' "$jobs" | grep -c .)" -lt 5 || return 1
  sbatch --mem=16G --parsable --chdir="$PH_REPO" --output="$PH_OUT/%j.log" \
    "$PH_REPO/experiments/clocked_trials/$1.slurm" "$2"
}
for shard in 0 1 2 3; do submit_clock_study run "$shard" || break; done
# In a separate wave after verifying the registered study
for shard in 0 1 2 3; do submit_clock_study stress "$shard" || break; done
```

The standard script requests 55 minutes and the extension requests 30 minutes per task. The first wave writes observations.json.gz, the extension writes stress.json.gz, both in job-specific subdirectories. The two ledgers map each original output into the checked-in evidence directory. Repeated timing measurements will differ. Interpret any numerical discrepancies across devices or software versions before combining evaluations.
