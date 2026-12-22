# W1 · Isambard execution

[Study design](WIDTH_LOCK.md) · [Recorded jobs](evidence/width.json) · [Notebook](../../docs/parallel_hypotheses/results.html#next)

## Completed jobs

| Job | EBR seed | Source solver | Work |
| --- | --- | --- | --- |
| 9847974 | 17 | 9772335 | Fit the local reader and generate attempts |
| 9847979 | 53 | 9772336 | Same |
| 9847983 | 107 | 9772337 | Same |
| 9848425 | all three | the three jobs above, in that order | Select, time, grade and compare |

All four completed successfully. See [results](WIDTH_RESULTS.md). Each uses one GH200. Parents have a 540-minute wall limit. Evaluation has a 240-minute limit. The launcher checks the entire user queue under the shared submission lock. The dependent request counts toward the five-job limit even before it starts.

## Reproduction

Use the verified [A3 evaluation sources](evidence/q1.sha256), the original solver tree, reader cache 9774300, and the same pinned container. To reconstruct the two bundles in a fresh private staging directory, run from the repository root.

```bash
bash experiments/normalized/width_stage.sh "$base/q1" "$stage/wfit1"
bash experiments/normalized/width_stage.sh "$base/q1" "$stage/wscore1" "$stage/wfit1"
for tag in wfit1 wscore1; do
    cmp "$stage/$tag/hashes.txt" "experiments/normalized/evidence/$tag.sha256"
done
```

The two code directories on Isambard are under `width/src` in the normalized root. The [launcher](width_submit.sh) takes a fit version and seed, or a score version and the colon-separated parent IDs in seed order. It records every submission in `width/requests.txt`. On failure, preserve the ledger, identify the error, and stage any change under a fresh version. A different fit manifest requires a matching evaluation bundle. Never splice in a partial run.

The [fit job](width_fit.slurm) checks the source, recreates the first archived 42-step batch for each checkpoint and generates the new training grids. A separate process receives the test inputs after training. The [score job](width_score.slurm) validates the parents and freezes all decisions before reading answers. Each attempt retains its noise stream when it changes solver. Mixed results pair each anchor first with the next seed, then the previous seed in cyclic order.

## Verification and interpretation

Run [width_snapshot.py](width_snapshot.py) in the normalized root. Check for accounting failures, stale code, or absent receipts in each row. Only a completed score job with verified receipts can supply the aggregate. Compare the SHA-256 digest of the unmodified aggregate to the snapshot. Keep weights, grids, row-level decisions and labels on Isambard.

Read the primary effect first, then the two controls that retain early answers. A wider schedule can gain either because it finds a missing grid or because the reader chooses better. The mechanism counts use availability and the primary comparison uses the returned answer. Distinguish an alternative shortest path from an invalid path. A smaller depth per attempt need not reduce device latency. Only attach times marked `paired_with_scored_policy` to the corresponding scores. Retain the timing sample size, donor direction and any discrepancies for larger packed batches.
