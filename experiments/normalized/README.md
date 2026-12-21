# Maze-Hard · selection, computation and revision

[Open the HTML research notebook](../../docs/parallel_hypotheses/results.html) and select the green panel for the current study. The notebook is a dated snapshot. [Training records](evidence/jobs.json) report optimizer steps and loss, separate from test accuracy.

## What we are trying to establish

A solver produces alternative grids. A reader ranks them without changing them. A separate model can decide which puzzles deserve more work. A revision network must earn credit by generating a solution that the original set lacked. These are different abilities. The [frozen protocol](LOCK.md) defines the primary comparison and [independent review](CRITIQUE.md) gives the main risks.

| Question | Controlled change | What counts |
| --- | --- | --- |
| A1/A2 · Can we reproduce EBR? | Three random initializations, original 1,000 training mazes, 50,000 updates each | Compare the three final moving averages against the published one-start and five-start results at 336 steps. Include all seeds, mean, SD and synchronized runtime. |
| A3 · Does spatial context help? | On a fixed bank, compare the [multiscale reader, matched local scorer and scalar control](SELECTION.md) with energy and voting | Primary is reference exact match, full minus local. Require the paired lower 95% limit above zero and a positive effect per solver fit. Track strict and any-shortest outcomes, including switches between valid paths. |
| A3 · Is ranking worth its cost? | Give a separate solver continuation the same additional GPU time used by the reader | Include candidate collection, training and deployment. Compare adaptive depth with full depth. Account for batch quotas. |
| B · Does it transfer? | Keep Maze-Hard fixed across EBR, FPRM and TRM. Remove solver-specific energy. | Separate frozen transfer from fitting on each solver's predictions. Report original orientation separately from rotations and reflections. |
| C · Can one attempt help another? | [Prototype](REVISION.md) with intact histories, private evidence, local averages or shuffled source identities | Count new valid grids when all originals failed, then measure which were returned and which earlier successes were lost. Compare against extra solver work at the same cost. |

The primary study uses only binary exact-match labels from supplied training answers. The [training audit](contrast.py) first checks whether those labels distinguish candidates. The [selector](selection.py) and [revision network](revision.py) are untrained. The second protocol lock will specify sampling and optimizer choices after the training-only audit. The [paired analysis](paired.py) fixes the statistical unit for the full-depth primary comparison. It averages fits within each layout and uses a multinomial bootstrap over the seven possible sums of three signed differences. This is equivalent in distribution to drawing all 1,000 layouts with replacement. A constant effect gives no informative bootstrap interval. Routing policies require separate batch-level resampling.

## What prior runs show

The [earlier public evaluation](../official_eval/README.md) includes methods with extra training data. The [independent generated sample](../robustness/OUTCOMES.md) tests fixed, previously trained methods. Both are separate from the new three-seed reproduction. The [FPRM test](../family_transfer/OUTCOMES.md) reused the EBR reader without refitting. Sudoku digit forks remain a [separate search experiment](../branch_controls/OUTCOMES.md).

The new [switch analysis](evidence/transitions.json) is retrospective. It reuses recorded outcome flags and checks their digests. A strict success is any shortest path with all other cells preserved. An exact success matches the dataset's particular grid. The [dataset audit](evidence/ties.json) found several shortest paths on every original layout. No tie-breaking algorithm enters the learned scorer.

| Change of method | Paired decisions | Strict gains / losses | Net exact from failure ↔ reference | Net exact from other valid ↔ reference |
| --- | ---: | ---: | ---: | ---: |
| Public test, voting → reader | 2,000 | 28 / 1 | +20 | −6 |
| Generated mazes, voting → reader | 6,144 | 94 / 1 | +72 | −23 |
| Generated mazes, full → selective depth | 6,144 | 0 / 0 | 0 | −2 |
| FPRM, original view → frozen reader | 32,768 | 2,487 / 4 | +396 | −20,647 |

A positive count means a gain for the second method. The last two columns add to the net change in exact successes. Each row repeats layouts across deployments. FPRM uses four readers per layout on 8,192 layouts, with the original-view decision repeated against each. For this comparison, changing to a different valid route accounts for the large exact-match deficit. The reader overlooked 9 available strict solutions but 22,531 available exact grids. On the 3,072 generated EBR mazes it overlooked one available strict solution and 101 available exact grids. Better ranking has more room to improve exact match than strict success in this setting.

## First checkpoint and follow-up checks

[Training records](evidence/jobs.json) cover jobs 9772335, 9772336 and 9772337. [At 5,000 updates](evidence/restore.json) all three had a valid digest, 15 moving-average tensors and optimizer state for all nine Muon and six AdamW tensors. The [read-only check](check_resume.py) loaded the model, EMA, optimizer, clipping and sampler state on CPU at Isambard. It verified the presence of the saved carry and random states. This does not test bitwise GPU restart behavior.

We queued the benchmark as job 9774297 and training-prediction audit as job 9774300. Both require all three training jobs to succeed. The audit trains no reader. A completed training job and a verified benchmark result are separate events.

All three training jobs completed 50,000 updates with ten saved checkpoints each. Checksums of the three final exports and their receipts passed. The [C3 training line](../cooperative/README.md) runs separately with generated layouts and extra supervision.

### Benchmark memory record

Jobs 9774297 and 9781505 ran out of device memory during the first seed, before any scoring. The device exposed 95 GiB to CUDA. The second attempt used `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. The 12.88 GiB buffer still exceeded 12.31 GiB free. A synthetic investigation also found that splitting energy gradients across smaller batches could change final answers. We excluded that approach from the benchmark.

Job 9781756 retains the expandable allocator. It uses [retain.py](retain.py) as benchmark.py and the unchanged [benchmark.py](benchmark.py) as unblocked.py in the [f3 package](evidence/f3_evaluate.sha256). In evaluation, `grad_cycles` controls how many state transitions are kept for the convergence calculation. Keep only the final two transitions consumed by the existing convergence window. Training used the original seven. Preserve every solver step, noise draw shape, full rollout batch, gradient measurement batch and evaluation choice. The [synthetic regression](test_benchmark.py) compares both widths and both retention settings through all 16 segments. It reproduced every scalar, grid and RNG state. This does not establish GPU equivalence. The two failed runs cannot supply corresponding GPU outputs. Scheduler dependencies had aged out by the third submission. The submission explicitly checked completed parent states and file receipts. The downstream verifier still checks all three seeds and identities before the first model call.

## Operations and provenance

1. Reproduce the [pinned upstream tree](https://github.com/wwillchen/ebr/tree/5036bda850a3db12f0db381935d1a4cbbfda9c30) and [original data](https://huggingface.co/datasets/sapientinc/maze-30x30-hard-1k/tree/549754de3d67eebe57b6b22c7d226b9412d55b07). Keep only train.csv, the upstream source and Python dependencies under the solver input directory. Use the NVIDIA PyTorch 25.05 ARM container with Hydra 1.3.2 and OmegaConf 2.3.0. The source and data conversion digests are checked by [solver.py](solver.py). The EBR tree precedes other packages on the Python path. The default launcher trains only on Isambard.
2. Keep separate solver, evaluate and reader directories. Each contains data, src and jobs. Store the [training bundle](evidence/s1.sha256) in solver/src/s1. Use the digest list as hashes.txt and a copy of the input manifest as inputs.txt. With PH_SIF set to the container, run `bash src/s1/submit.sh s1 SEED` from solver. Only seeds 17, 53 and 107 are registered. Use a fresh job directory on restart. The optional third argument is a verified previous job ID of the same seed. The 8 h 45 min guard saves full state before the 9 h wall limit. Check status and the latest checkpoint digest before resuming.
3. Put the test CSV only under evaluate/data. Stage the [evaluation](evidence/f1_evaluate.sha256) and [training audit](evidence/f1_reader.sha256) bundles separately. [after.sh](after.sh) schedules one five-hour allocation per task after all three training jobs succeed. Each allocation uses one GPU and processes the three seeds serially. [follow.py](follow.py) checks identities, training completion and final weight hashes. An interrupted or resumed run requires manual verification of the full chain. The automatic path rejects it. Only the evaluator reads the public test. No raw predictions, model weights, training files or optimizer states belong in Git.
4. [benchmark.py](benchmark.py) evaluates sample zero and minimum energy of the same five attempts at the original batch size. A separately timed single-start deployment uses different random packing. Its runtime accompanies the sample-zero accuracy. A five-start replay must reproduce predictions and energies. A failed full-batch execution cannot silently switch to a smaller benchmark. [contrast.py](contrast.py) generates panels using training inputs only and compares the final EMA with the exported weights. The full checkpoints contain trainer state, including carried labels. The proposal generator receives only the frozen solver, inputs and random draws. Scoring follows prediction sealing.
5. For a dashboard refresh, run [snapshot.py](snapshot.py) from the private solver directory and copy the aggregate JSON to [evidence/jobs.json](evidence/jobs.json). To reproduce the retrospective audit run `python -m experiments.normalized.transitions PRIVATE_ARCHIVE_ROOT` at the repository root with the archived official and robustness outcomes. Run `python -m pytest -q experiments/normalized experiments/submission/atlas` and follow the [HTML build instructions](../submission/atlas/README.md). Local checks use synthetic tensors and sampler fixtures only.
