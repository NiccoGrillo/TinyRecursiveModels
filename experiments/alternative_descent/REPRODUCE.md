# Reproducing the Maze-Hard continuation

Use Isambard-AI for the solver and all training. The reader can run the numerical evidence checks without importing PyTorch. Start at the repository root.

```bash
PYTHONPATH=.:scripts python -m pytest -q experiments/alternative_descent
```

## Source materials

* [Official EBR repository](https://github.com/wwillchen/ebr/tree/5036bda850a3db12f0db381935d1a4cbbfda9c30), MIT. Use a detached checkout of the exact revision in [the manifest](evidence/manifest.json) in a private staging directory. Its source and weights remain outside the TRM fork.
* [Released EMA checkpoint](https://huggingface.co/wxingxu/ebr/blob/da0172a51409281079094bb5f6d19b5bdc1c44bb/maze-hard/maze.pth) and [training file](https://huggingface.co/datasets/sapientinc/maze-30x30-hard-1k/blob/549754de3d67eebe57b6b22c7d226b9412d55b07/train.csv). Verify SHA-256 with the manifest. The model loader uses weights-only loading, explicitly drops the obsolete q_head and requires exact matching of all remaining tensors. [The official loader](https://github.com/wwillchen/ebr/blob/5036bda850a3db12f0db381935d1a4cbbfda9c30/utils/checkpoint.py#L393-L426) describes the compatibility change. The first training driver applied D4 to both inputs and outputs. The corrected driver transforms only selected unsupervised prefixes. No generated maze or synthetic labels are used.
* Keep the test split out of the training input directory. There is no automatic evaluation hook. The untouched and continued serial controls must remain in the comparison. The official 50k EMA has already seen these training rows. No claims of training from scratch or of development on a completely new benchmark.

## On Isambard

Use a fresh private directory as ROOT in the existing project allocation. Place the selected upstream archive in data/ebr, extracted so that it contains models and evaluators. Place the pinned checkpoint in data/maze.pth and the CSV in data/maze/train.csv. Set DEST to a new source folder under ROOT/src. Copy the files in this directory into DEST including the lock. PH_SIF points to the existing pytorch_25.05-py3.sif. Check that the code digests in the manifest all match. Extra evaluation and analysis files may have been added since submission. Run the preflight first.

```bash
set -euo pipefail
umask 077
export ROOT DEST PH_SIF
mkdir -p "$ROOT/jobs"
launch_solver() {
    local minutes="$1"
    shift
    local jobs
    jobs=$(squeue --me --all -r -h)
    test "$(printf '%s\n' "$jobs" | awk 'NF{n++}END{print n+0}')" -lt 5
    test "$minutes" -le 540
    sbatch --parsable --time="$minutes" --mem=56G --chdir="$DEST" \
      --output="$ROOT/jobs/%j.log" "$DEST/run.slurm" "$@"
}
launch_solver 15 check
launch_solver 15 audit
```

Inspect both results before training. Job 9630832 failed at Triton driver detection. The adapter now resolves the already loaded driver in the container and adds a symlink in the private job directory. This uses the NVIDIA driver already available to PyTorch. No system libraries change. Job 9630842 checked native replay. Job 9630857 checked the first design. Job 9630865 checked the amended design used in training. Source hashes are in [checks.json](evidence/checks.json). The jobs used 20, 35, 28 and 31 GPU-seconds respectively. The archived packages are check1, check2, audit1 and audit2 under the project root ph-energy-6f2d7e1/src.

```bash
launch_solver 180 fit serial 17
launch_solver 180 fit opposed 17
launch_solver 180 fit width 17
launch_solver 180 fit opposed 53
launch_solver 180 fit width 53
```

The [first driver](https://github.com/NiccoGrillo/TinyRecursiveModels/blob/e5225779624107485d16d70b8701de997d76ad46/experiments/alternative_descent/fit.py) is in train1. The current driver is in train2. Use separate source folders, exactly the files listed under common.code in the matching manifest. Call the same five commands on both versions. Jobs write environment.json, slurm.txt, source.sha256, config.json, train.jsonl and eight EMA snapshots into jobs/$SLURM_JOB_ID. Require done.json with a matching ema_sha before evaluation. Check the curriculum hashes across arms at the same seed. The job clock and real allocation are recorded by Slurm. For all jobs preserve the command below and actual limits. An unused allocation is not time spent.

```bash
TZ=UTC sacct -nX -P -j "$IDS" --format=JobID,State,ExitCode,ElapsedRaw,Submit,Start,End,TimelimitRaw,AllocTRES
```

## Correction, evaluation and offline verification

Use [recovery.json](evidence/recovery.json) for the corrected driver and [RECOVERY.md](RECOVERY.md) for what changed. The restored orientation check runs at startup. Save the original label audit using the command below. It rejects any other file by hash. It does not import a model.

```bash
python experiments/alternative_descent/labels.py "$ROOT/data/maze/train.csv"
```

On Isambard, stage the files predict.py, descent.py, backbone.py, score_queue.py, run.slurm, LOCK.md and RECOVERY.md along with both JSON manifests (manifest.json and recovery.json at the top level) in a private directory under ROOT/src, selected as DEST. The internal package is score1. In a reproduction use your own training IDs as the manifest keys in the same order. Check that the actual hashes match the training inputs. After all ten training jobs finish, validate their final hashes and clocks before staging the [official test CSV](https://huggingface.co/datasets/sapientinc/maze-30x30-hard-1k/blob/549754de3d67eebe57b6b22c7d226b9412d55b07/test.csv) at data/maze/test.csv.

```bash
python3.11 "$DEST/score_queue.py" --check-fits
# Once the verified test split is staged, run one queue controller only.
python3.11 -u "$DEST/score_queue.py"
```

The scheduler checks all outstanding user jobs and keeps the total at five or below. Each evaluation gets one GPU and a 90-minute limit. A private jobs.tsv records requests. The controller checks each completed result and stops on a failed job. It can resume from the ledger. Evaluations use unaugmented inputs, two independent sets of draws, five starts at once per maze, 20 mazes per batch and matched resets before each pass. Each core and selection interval is measured after synchronization. Half-budget diagnostic readout and archival transfers are excluded from full-budget latency. Report elapsed time separately. Solver calls have no target argument.

Collect only the small artifacts needed for verification. The local analysis commands expect one subdirectory per job ID within JOBS. For the ten training jobs retain config.json, train.jsonl, environment.json and done.json. For evaluation retain predict.json, environment.json and outcomes.npz. The per-start archive contains exact, official shortest, strict shortest and pre-write flags, energy and winners. Leave predictions.npz and all parameter files in the private job directories.

```bash
python -m experiments.alternative_descent.training_history --help
python -m experiments.alternative_descent.report "$JOBS" --recipe original --out original.json
python -m experiments.alternative_descent.report "$JOBS" --recipe d4 --out d4.json
```

Do not pool the two protocols. Both use the same released control and test mazes. The 808-row result is a subset of the retrospective 1,000-row result. The interventions act at every write. Consequently the last set of released predictions can differ across replays.

## Published evidence replay

Copy the exact jobs.tsv and allocation.psv into evidence. From the repository root the following commands replay every primary comparison, the interventions, both training protocols and the independent follow-up analyses. Add `--write` to verify only when regenerating summaries. No PyTorch or source puzzles are needed.

```bash
E=experiments/alternative_descent/evidence
python -m experiments.alternative_descent.verify
for analysis in availability depth final_pool mixed_pool
do
  python -m "experiments.alternative_descent.$analysis" "$E/jobs" --out "$E/$analysis.json"
done
python -m experiments.alternative_descent.plot_cost
python -m experiments.alternative_descent.plot_training
```

[Availability](evidence/availability.json) and [depth](evidence/depth.json) measure selection and diminishing returns. [Final pools](evidence/final_pool.json) and [mixed pools](evidence/mixed_pool.json) are retrospective. Recovery metadata and the upstream commit are pinned by SHA. The control schedule, hashes, device details and per-job training logs are checked against the aggregate reports.
