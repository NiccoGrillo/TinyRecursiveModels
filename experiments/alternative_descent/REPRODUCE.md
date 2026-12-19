# Reproducing the Maze-Hard continuation

Use Isambard-AI for the solver and all training. The reader can run the numerical evidence checks without importing PyTorch. Start at the repository root.

```bash
PYTHONPATH=.:scripts python -m pytest -q experiments/alternative_descent
```

## Source materials

* [Official EBR repository](https://github.com/wwillchen/ebr/tree/5036bda850a3db12f0db381935d1a4cbbfda9c30), MIT. Use a detached checkout of the exact revision in [the manifest](evidence/manifest.json) in a private staging directory. Its source and weights remain outside the TRM fork.
* [Released EMA checkpoint](https://huggingface.co/wxingxu/ebr/blob/da0172a51409281079094bb5f6d19b5bdc1c44bb/maze-hard/maze.pth) and [training file](https://huggingface.co/datasets/sapientinc/maze-30x30-hard-1k/blob/549754de3d67eebe57b6b22c7d226b9412d55b07/train.csv). Verify SHA-256 with the manifest. The model loader uses weights-only loading, explicitly drops the obsolete q_head and requires exact matching of all remaining tensors. [The official loader](https://github.com/wwillchen/ebr/blob/5036bda850a3db12f0db381935d1a4cbbfda9c30/utils/checkpoint.py#L393-L426) describes the compatibility change. D4 is applied identically to inputs and outputs. No generated maze or synthetic labels are used.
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

The training package is train1. Jobs write environment.json, slurm.txt, source.sha256, config.json, train.jsonl and eight EMA snapshots into jobs/$SLURM_JOB_ID. Require done.json with a matching ema_sha before evaluation. Check the curriculum hashes across arms at the same seed. The first job's reset, clock and real allocation are recorded by Slurm. For all jobs preserve the command below and actual limits. An unused allocation is not time spent.

```bash
sacct -nX -P -j "$IDS" --format=JobID,State,ExitCode,ElapsedRaw,Start,End,TimelimitRaw,AllocTRES
```
