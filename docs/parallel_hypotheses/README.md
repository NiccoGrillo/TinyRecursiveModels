# Reading the results

[Working paper](../../experiments/submission/paper.pdf) · [Research priorities](RESEARCH.md) · [Last verified findings](../../experiments/normalized/C9_MATCHED.md) · [C11 verification](../../experiments/normalized/C11_RETURN.md)

**For the interactive results**, download [results.html](results.html) and [Parallel-Hypotheses-Archive.html](Parallel-Hypotheses-Archive.html) into one folder, then open the first file. Both work offline. On the scoreboard, open **26 Dec · After eight failures** for the paired retry analysis. In **Scaling & runs** the timestamp belongs to the saved cluster check. C11 has no verified test result yet.

## How to read a number

* **Available** asks whether any attempt produced an acceptable solution. **Returned** checks the reader's single choice. **Retrieval** divides the latter by the former. Comparisons of retrieval alone can change when a generator changes the set of solvable puzzles.
* **Strict** accepts any shortest route that leaves all other cells intact. **Exact** requires the particular reference grid. Keep both when comparing with published results.
* **Depth** counts successive updates on a path. Total steps add all attempts. Eight attempts of 42 steps require 336 total updates and 84 sequential updates when run as two successive groups of four. Only measured end-to-end times show speed.
* **One draw versus three** explains some small differences. The [first comparison](../../experiments/normalized/MIX_LOCK.md) used one noise draw per solver. The [C9 replay](../../experiments/normalized/C9_RESULTS.md) used three. [W1](../../experiments/normalized/WIDTH_RESULTS.md) used its own readers and draws. Compare rows within a study.

## For replication

[Experiment index](../../experiments/normalized/README.md) · [Source comparisons](PRIOR_ART.md) · [Notebook build](../../experiments/submission/atlas/README.md) · [Dated technical log](STATUS.md) · [Historical navigation](ARCHIVE.md)
