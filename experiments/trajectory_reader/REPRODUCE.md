# Training and timing the reader

The experimental specification and neural sources were published at [600a08f](https://github.com/NiccoGrillo/TinyRecursiveModels/commit/600a08f348be9af96e2c53b4a4c27969f766259b) before generating any training histories or the independent 4,000-maze evaluation file. Read [LOCK.md](LOCK.md) before running. All computation involving models is on Isambard.

## Preparing the private inputs

Use the [parent study instructions](../alternative_descent/REPRODUCE.md) for the frozen release, upstream source tree, train.csv, 25.05 PyTorch image and final serial-17 checkpoint. In a separate private job root create data/ebr, data/maze, src, jobs and jobs/9632856. The original run uses ph-reader-755d1c0. Copy the original config.json, done.json, ema_8000.pt for job 9632856 into its job directory. Keep all test data outside this root during training. The script verifies the solver and checkpoint digests, including the original implementation of descent.py and backbone.py.

The transfer split is independently defined in [the earlier study](../maze_transfer/REPRODUCE.md). Use its generator and private files to enforce exclusions. This creates a separate file for the reader experiment.

```bash
P=experiments/trajectory_reader
"$PRIVATE/generate" 90590177 4000 4 > "$PRIVATE/reader-test.csv"
python -m experiments.trajectory_reader.data "$PRIVATE/reader-test.csv" \
    "$PRIVATE/transfer.csv" "$PRIVATE/development.csv" --official "$OFFICIAL" \
    --out "$PRIVATE/reader-validation.json"
cmp "$P/evidence/validation.json" "$PRIVATE/reader-validation.json"
```

## Source packages

Training package reader2 contains reader.slurm, DATA.md, capture.py, reader.py, ranker.py, audit_reader.py and train_reader.py, plus the parent study's backbone.py, descent.py and predict.py. The evaluation package readerjudge1 adds test_trace.py and score_reader.py. Use separate directories in ROOT/src. Each has a hashes.txt created with `sha256sum *.py *.md reader.slurm`. Copy queue_fits.py into ROOT/src, outside either package. Load the launch environment used in the original comparison. Set ROOT to the private study root, PH_SIF to the existing PyTorch container and DEST to the absolute path of the relevant package. All three are exported variables. Run the following helper only when other submitters are idle.

```bash
set -euo pipefail
umask 077
export ROOT PH_SIF
export DEST="$ROOT/src/reader2"
launch_reader() {
    local minutes="$1" outstanding job
    shift
    test "$minutes" -le 180
    outstanding=$(squeue --me --all -r -h -o "%i")
    test "$(printf '%s\n' "$outstanding" | awk 'NF{n++}END{print n+0}')" -lt 5
    (cd "$DEST" && sha256sum -c hashes.txt)
    job=$(sbatch --parsable --time="$minutes" --mem=56G --chdir="$DEST" \
        --output="$ROOT/jobs/%j.log" "$DEST/reader.slurm" "$@")
    echo "${job%%;*} ${DEST##*/} $minutes $*" | tee -a "$ROOT/src/jobs.txt"
}
launch_reader 120 capture 9632856
launch_reader 120 capture released
```

Each job uses one GH200 and four CPUs. After both finish, set SERIAL and RELEASE to their respective **capture** job IDs. Read trace.json. The two actors must reproduce their reference trajectories on training inputs and yield diverse histories.

```bash
launch_reader 25 audit_reader "$SERIAL" "$RELEASE"
# After audit completion, inspect audit.json and set AUDIT to its ID.
python3.11 -u "$ROOT/src/queue_fits.py" "$AUDIT"
```

The two-slot controller checks the global queue too. It records each request, validates completed fits and stops on a failure. The three-hour ceiling is an upper bound. Training requests use a two-hour limit. Fit duration, work, gradient health and learning curves are recorded separately. Keep cache.pt, ema.pt and all trajectory chunks on private storage.

## Evaluation and evidence replay

Only after all eight fits finish, check their histories and digests before staging reader-test.csv as data/maze/test.csv. Set FITS to the Bash array of eight training IDs. The two test_trace jobs make paired histories from question tensors. Set FIRST and SECOND to their IDs in order after checking test.json. Score jobs consume both training seeds per draw. Each first times the full uncached policies on the same training inputs, then commits the candidate choices and scores in memory for all 4,000 cases before materializing answers for grading.

```bash
export DEST="$ROOT/src/readerjudge1"
launch_reader 180 test_trace 71317
launch_reader 180 test_trace 151931
# Once the traces are complete
launch_reader 120 score_reader "$FIRST" "${FITS[@]}"
launch_reader 120 score_reader "$SECOND" "${FITS[@]}"
```

Copy src/jobs.txt to evidence/jobs.txt. Use the same TZ=UTC sacct fields as the parent study for evidence/allocation.psv. Under evidence/jobs/ID collect environment.json plus trace.json for capture, audit.json for the CUDA audit, config.json, done.json and train.jsonl for each fit, test.json for each test trace and score.json plus groups.npz for each scoring job. No inputs or decoded boards are needed for numerical replay.

```bash
python -m pytest -q experiments/trajectory_reader
python -m experiments.trajectory_reader.verify
```

The verifier reconstructs training histories, checks the sources, checkpoint digests, schedules, data, hardware, timing and combined request cap, and recomputes all paired estimates. Its `--write` flag regenerates the JSON results after collection. Bootstrap intervals use independent layouts and condition on the trained fits and draw streams. They cannot establish equivalence for identical score vectors.
