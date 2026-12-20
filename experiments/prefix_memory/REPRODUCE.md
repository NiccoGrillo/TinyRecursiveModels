# Reproducing the nested memory study

Use [the inherited EBR sources](../alternative_descent/REPRODUCE.md) at the pinned revision and the [pinned generator and independent validator](../maze_transfer/REPRODUCE.md). The initial EMA SHA-256 begins 812d1092 and is checked in full by [backbone.py](../alternative_descent/backbone.py). No weights, maze layouts or solution grids belong in this repository. Use a private staging tree and the existing Isambard-AI project. The run root is ph-width-0020b2b, an additive study based on 0020b2bc7d5238b8626c4855cbc3d98a5ed32d26.

## Tables and source packages

Rebuild the four exclusions, following the [transfer chain](../energy_transfer/REPRODUCE.md). OLD contains maze/{train,test}.csv, maze-transfer-dev.csv, transfer.csv, reader-test.csv and rank-test.csv. Only the wall masks of the official test file enter the process. The CPU workflow can be run on an isolated machine with PyTorch, NumPy and pytest. No solver fitting is required on the local machine.

```bash
set -euo pipefail
umask 077
export PYTHONPATH=.:scripts OMP_NUM_THREADS=2
P=experiments/prefix_memory
python -W error -m pytest -q "$P"
c++ -O3 -std=c++17 -pthread experiments/maze_transfer/generate.cpp -o "$PRIVATE/generate"
"$PRIVATE/generate" 7910737 32768 4 > "$PRIVATE/train.csv"
"$PRIVATE/generate" 7910731 1024 4 > "$PRIVATE/dev.csv"
"$PRIVATE/generate" 7910747 8192 4 > "$PRIVATE/test.csv"
python -m experiments.prefix_memory.data "$OLD" "$PRIVATE" "$PRIVATE/validation.json"
cmp "$PRIVATE/validation.json" "$P/evidence/validation.json"
for tag in audit2 train1 eval1; do
    dest="$PRIVATE/$tag"
    mkdir "$dest"
    cp "$P"/{LOCK.md,run.slurm,solver.py,memory.py,protocol.py,io_utils.py} "$dest/"
    cp "$P/evidence/validation.json" experiments/alternative_descent/backbone.py "$dest/"
    case "$tag" in
      audit2) cp "$P/audit.py" "$dest/" ;;
      train1) cp "$P/fit.py" "$dest/" ;;
      eval1) cp "$P"/{evaluate.py,SCORING.md,metrics.py} "$dest/" ;;
    esac
    (cd "$dest" && shasum -a256 *.py *.md *.json run.slurm > hashes.txt)
done
```

The staged tree has src/{audit2,train1,eval1}, src/queue.sh, jobs/ and data/{ebr,maze.pth,train.csv,dev.csv}. Generate data/source.sha256 on the trusted source before upload, covering the 73 EBR files excluding .git, the weights and both CSVs. The EBR archive digest is in the [original manifest](../alternative_descent/evidence/manifest.json). Compare source files using their content hashes. Tarball modification times may differ. Never mix jobs from two run roots.

## On Isambard

The study uses one GH200 per request with the existing pytorch_25.05-py3.sif. Run the following from the private run root, with PH_SIF set to its absolute image path. Use exactly one foreground issuer. [queue.sh](queue.sh) checks every job against the live pending and running count and requires a complete audit before fitting. Recheck allocation state and the ledger after any disconnect. Do not retry a command until confirming whether it produced a job. Audit and training packages share byte-identical frozen solver files.

```bash
bash src/queue.sh audit2 20 audit
# After successful audit, set AUDIT to its Slurm ID. Issue as slots permit.
bash src/queue.sh train1 240 fit exchange 17 "$AUDIT"
bash src/queue.sh train1 240 fit private 17 "$AUDIT"
bash src/queue.sh train1 240 fit exchange 53 "$AUDIT"
bash src/queue.sh train1 240 fit private 53 "$AUDIT"
bash src/queue.sh train1 240 fit plain 17 "$AUDIT"
# Wait for a slot before this sixth request.
bash src/queue.sh train1 240 fit plain 53 "$AUDIT"
```

[Jobs](evidence/jobs.txt) list job ID, package, time limit in minutes and command. The first audit used [this version](evidence/audit1.py.txt). It stopped on the small-panel token-change assertion. Slurm cancelled all four afterok dependents before allocation. Audit2 retains those three layouts for diagnosis and adds 192 predetermined training rows. It measures the differences immediately after casting and six-step recovery, retaining the positive token-change criterion for private and disabled reads. No training package, objective, source split or test criterion changed.

Inspect each jobs/ID/config.json, train.jsonl and done.json. Record counts and plan digests. The strata axes are log2(width), segment minus one and count type. Count types are layouts, correct roots, any exact, exact lanes, distinct grids, distinct grids where all missed, all missed, additional layouts solved by the second half and distinct exact grids. Training uses the reference, so these counts do not measure permissive path validity.

After all training is complete, verify the fits and copy the fixed test.csv into data. For each training ID FIT, use `bash src/queue.sh eval1 240 evaluate "$FIT" full` as slots permit. Repeat with self and cross for the two exchange fits. Validate [SCORING.md](SCORING.md) and [LOCK.md](LOCK.md) before interpreting the endpoints. All paths and lists in this file are scoped to the new study. Prediction grids, checkpoints and the Slurm environment dump stay private.

## Replay the public outcome records

The six full evaluations are available. For each, the evidence folder contains environment.json, predict.json and outcomes.npz. The compressed files hold energies, score flags, winner and earliest identical-grid indices. The private grids remain on the cluster. The reporter verifies source, schedule and artifact hashes, array shapes, minimum energy decisions and any intervention prefixes. It lists missing interventions explicitly. The retrospective examples were chosen after looking at the results.

```bash
python -m experiments.prefix_memory.report --out "$PRIVATE/report.json"
python -m experiments.prefix_memory.failures > "$PRIVATE/failures.json"
cmp "$PRIVATE/report.json" experiments/prefix_memory/evidence/report.json
cmp "$PRIVATE/failures.json" experiments/prefix_memory/evidence/failures.json
```
