# Reproducing the conditional trajectory experiment

Use the private Isambard-AI project and the [pinned solver](../alternative_descent/REPRODUCE.md). This run root is ph-branches-9d69927. Preserve prior experiments. Never place training data, official source files, private labels or weights in Git.

## Split preparation on CPU

Follow the [earlier generation chain](../prefix_memory/REPRODUCE.md) for OLD. Include the preceding study's three CSVs under OLD/prefix. The independent validator checks every shortest label. It excludes previously seen wall geometries up to reflection and rotation. Only wall masks are read from the official test. These are larger supervised datasets from the same generator, with a different data allowance from the original release.

```bash
set -euo pipefail
umask 077
export PYTHONPATH=.:scripts OMP_NUM_THREADS=2
P=experiments/conditional_paths
python -W error -m pytest -q "$P"
c++ -O3 -std=c++17 -pthread experiments/maze_transfer/generate.cpp -o "$PRIVATE/generate"
"$PRIVATE/generate" 8051201 65536 4 > "$PRIVATE/train.csv"
"$PRIVATE/generate" 8051197 1024 4 > "$PRIVATE/dev.csv"
"$PRIVATE/generate" 8051207 16384 4 > "$PRIVATE/test.csv"
python -m experiments.conditional_paths.data "$OLD" "$PRIVATE" "$PRIVATE/validation.json"
cmp "$PRIVATE/validation.json" "$P/evidence/validation.json"
dest="$PRIVATE/causal3"
mkdir "$dest"
cp "$P"/{LOCK.md,run.slurm,audit.py,branches.py,proposal.py,feedback.py,objective.py,schedule.py,train.py} "$dest/"
cp "$P/evidence/validation.json" experiments/{alternative_descent/backbone.py,prefix_memory/io_utils.py} "$dest/"
(cd "$dest" && shasum -a256 *.py *.md *.json run.slurm > hashes.txt)
```

The staged tree has src/causal3, src/queue.sh, jobs/ and data/{ebr,maze.pth,train.csv,dev.csv}. **Exclude test.csv from this root.** From ph-width-0020b2b/jobs copy only {9643692,9648455}/{ema_12000.pt,done.json,config.json} into data, retaining both directory names. Preserve code and checkpoint digests. Build data/source.sha256 from verified inputs relative to data, including the pinned upstream tree, both packages of ordinary weights and their metadata. The [adapter](branches.py) independently verifies the two final solver hashes, configs and inherited release. A new reconstruction with other trained weights changes the experiment. Keep the original digests and qualify any such replication.

## Isambard

Use the private pytorch_25.05-py3.sif with PH_SIF set to its absolute path. From the new run root run a single foreground issuer. Recheck the live account queue after a disconnect before attempting a submission. The [launcher](queue.sh) requires fewer than five pending or running jobs across the account. Every request is one GH200. The audit and all four training jobs must use identical source packages.

```bash
bash src/queue.sh causal3 30 audit
# Inspect the successful audit, then use its numeric Slurm ID as AUDIT.
bash src/queue.sh causal3 510 train peer 17 "$AUDIT"
bash src/queue.sh causal3 510 train temporal 17 "$AUDIT"
bash src/queue.sh causal3 510 train peer 53 "$AUDIT"
bash src/queue.sh causal3 510 train temporal 53 "$AUDIT"
```

[Audit](audit.py) checks exactly matched edited and unedited tails, the unchanged protected workers, nonzero gradients from the endpoint alone, the projection, carry at different widths and actual post-cast changes. Replay failures invalidate the current package. A post-cast change need not improve an answer. The audit uses training data. The [trainer](train.py) separately checks source identity against the audit. Every episode uses 48 packed trajectories per update for one to four stretches of 42 steps. The random schedule refreshes complete layouts only on a new episode. Recurrent state is detached between stretches. The source of random draws is reset before each update and each development pass.

Per fit the fixed budget is 20,000 updates with 40,320,000 native descents, 5,760,000 paired training-only descents, 1,440,000 endpoint energy readings and 480,000 challenger decisions. The arithmetic repair below adds 5,760,000 differentiable evaluations of the edited microsteps per fit. Count 51,840,000 actual microstep calls excluding development. Development checks add five passes of 256 layouts × 8 paths × 168 descents. Seed 17 draws 79,320 layouts and seed 53 draws 78,708. Each includes all 65,536 before reuse. Count controller and terminal checks separately in measured elapsed time. The 8 h 30 min is a job time limit.

## Evidence

Gather environment.json, audit.json for the successful audit and environment.json, config.json for each fit. From each immutable first checkpoint save its byte count and SHA-256, with the six JSON rows through step 300 from train.jsonl, under the keys job, ema_250_bytes, ema_250_sha and rows in launch.json. Use evidence/jobs/SLURM_ID for these files. Include src/jobs.txt and the Slurm accounting snapshot as evidence/jobs.txt and evidence/allocation.psv. The [launch checker](health.py) verifies code and data hashes, schedule, work, interventions, finite losses and gradients, common anchor counts and the development pass. It can run on CPU without weights.

```bash
python -m experiments.conditional_paths.health
```

A successful launch is a systems check. Retrieve final train.jsonl and done.json after completion. Check the SHA-256 of ema_20000.pt on Isambard, the two identical schedule hashes within each seed, all sources, durations and a single successful allocation for each training specification. Then use the [reserved protocol](LOCK.md). Keep the training root separate from evaluation. Never use development curves to select which EMA enters the locked comparison.

## Numerical repair before fitting

The [replay logs](evidence/audit_checks.txt) show each check. The first audit (9666831, [original files](evidence/causal1/)) stopped because the differentiable edited rollout did not reproduce its inference twin. The second (9666871, [modified step](evidence/causal2/branches.py.txt)) kept both attention kernels fused and matched their scale placement. The controller's edit, replacement and decision logits then matched exactly, yet all 24 endpoint energies and four token decisions differed. No fit used either package. Both used the same locked design, solver, inputs, targets and planned seeds.

For causal3 the training code calls the ordinary inference microstep on each edited state and re-evaluates the same state and noise through EBR's differentiable microstep. The next state uses the inference result exactly. The derivative uses the training computation at the actual state. This is a surrogate derivative of a rounded operation. It adds computation during training only. The two results are never allowed to evolve along separate state histories. The frozen model's parameters receive no updates. See [the adapter](branches.py), [the value and derivative rule](proposal.py), and the [analytical fixture](test_proposal.py).

The [third audit](evidence/jobs/9666873/audit.json) passed without weakening replay. It checks decision and proposal logits, chosen states, native and edited energies, unedited recovery, grids, histories, gradients from the endpoint alone and the absence of a second ending in deployment. At initialization, forcing the edit on the fixed 192-layout training panel changed 30 immediate token choices and 2,577 after recovery. These count changed tokens in 768 challengers, with no accuracy interpretation. The configuration has 423,304 trainable and 1,773,064 frozen parameters. See [requests](evidence/jobs.txt) and [accounting](evidence/allocation.psv).

## Paired prediction

Use a separate evaluation root, ph-consequences-841acb9. Copy the verified training inputs and manifest to data. For src/paired1 add SCORING.md, score.slurm, evaluate.py, paired_rollout.py, checks.py and ../prefix_memory/metrics.py to the flat causal3 source set above, preserving basenames. Regenerate hashes.txt including both Slurm scripts. Add score_queue.sh under src. Place each fit's config.json and ema_10000.pt under fits/ID. Use no test file for the smoke. Check the [replay and allocation](evidence/scoring.psv) before staging the reserved file. The [scoring plan](SCORING.md) fixes the random draws and all clocks.

```bash
bash src/score_queue.sh paired1 40 smoke both
# After completion and training checks, add done.json and verified ema_20000.pt to each fits/ID.
sha256sum fits/*/done.json fits/*/config.json fits/*/ema_20000.pt > fits.sha256
# Verify data/test.csv against the reserved digest in validation.json. Recheck slots before each request.
bash src/score_queue.sh paired1 330 first 17
bash src/score_queue.sh paired1 330 first 53
bash src/score_queue.sh paired1 330 last 17
bash src/score_queue.sh paired1 330 last 53
bash src/score_queue.sh paired1 330 wide both
```

Record src/jobs.txt and accounting as scoring.txt and scoring.psv in evidence. Per run copy environment.json, predict.json and outcomes_SEED.npz only, preserving job numbers. The latter contain flags and diagnostics. Keep nominated grids private. After collecting all requested artifacts run the following at the repository root.

```bash
python -m experiments.conditional_paths.report --smoke --out "$PRIVATE/development.json"
python -m experiments.conditional_paths.training_report --out "$PRIVATE/training.json"
python -m experiments.conditional_paths.report --out "$PRIVATE/report.json"
```
