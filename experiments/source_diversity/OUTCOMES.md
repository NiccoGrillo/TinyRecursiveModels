# Four attempts from each checkpoint

**Using the released solver for half of the starts improved success on new layouts.** At 42 steps a continued EBR paired with the original release reached **98.590%**, compared with **97.948%** using both continued solvers. The difference was **+0.642 percentage points [0.427, 0.858]**. It passed the [primary rule](PLAN.md) and both secondary comparisons. Exact reference agreement went the other way, falling by **1.096 points [0.713, 1.485]** relative to two continued solvers.

This is evidence for complementary failures among specific solver checkpoints. Every attempt runs independently. No branch receives a message or edits an answer here. A model that claims to benefit from such communication should beat a diverse set of independent attempts.

## Same eight starts, different sources

The first half uses a continued EBR, either seed 17 or 53. Keep those four guesses exactly fixed. Change the weights on the remaining four, with the same initial states and all subsequent noise. In all split methods, discard repeated grids separately within each group of four using energy. An individual reader picks the highest scoring eligible grid across both groups. The joint method uses one bank of eight and removes duplicates across that bank. It measures the cost of the original implementation.

| How eight attempts are run | Any valid route | Selected strict | Exact available | Exact returned | ms per maze |
| --- | ---: | ---: | ---: | ---: | ---: |
| One continued solver, joint | 97.449% | 97.433% | 94.495% | 93.280% | 43.69 |
| Same continued solver, split | 97.449% | 97.433% | 94.495% | 93.280% | 48.03 |
| Two different continued solvers | 97.980% | 97.948% | 95.331% | 93.764% | 47.98 |
| **Continued plus release** | **98.657%** | **98.590%** | **96.155%** | 92.668% | 48.14 |

Strict success requires one valid shortest route with all other cells preserved. The evaluator's shortest-path metric agrees on all the returned outcomes summarized here. Exact means the supplied reference. These are [8,192 new generated mazes](evidence/fresh.json). Both anchor models and all four separately deployed readers see the same layouts. Each method uses 336 solver descents. The [earlier replay](../native_comparison/MIXTURES.md) motivated this test. Differences in layouts, packing and random streams preclude a paired claim about the full-depth 98.625% result.

## Why did it improve?

Compare the mixture with the two continued models. On 16,384 layout and anchor combinations, the mixture introduced a correct option on 176 and removed the last one on 65, a gain of 0.677 points [0.470, 0.891]. The common first four contained a solution on 15,799 panels. Among the remaining 585, the release filled 365 gaps. The other continued model filled 254. The same release also had many failures its partner could cover.

Across 65,536 returned decisions, the mixture won 711 and lost 290. In 703 wins, the competing search had no valid route. In 255 losses the mixture had none. Where both had an option, 8 wins and 35 losses went against the mixture on balance. The reader overlooked 44 available answers with the release versus 21 with the second continued solver. The gain comes from offering the reader better alternatives despite this loss in selection quality.

The two anchor gains are +0.711 and +0.574 points. After averaging the repeated decisions within each layout, 134 layouts improved on balance and 82 worsened. Relative to the single continued model, both split and joint comparisons gave +1.157 points [0.906, 1.425], each with 910 gains and 152 losses. We computed the primary 95% and secondary 97.5% percentile intervals by resampling 512 intact batches of sixteen 20,000 times together across all deployments. Secondary comparisons were conditional on the primary and corrected as a family of two. Intervals describe layout variability for these fitted models and draws.

## Can it break a unanimous wrong answer?

Among [108 cases of identical wrong grids](RESCUE.md) under the joint single-checkpoint policy, switching four starts to the release recovered 23. Using the other continued fit recovered 17. The net six came from one anchor. This exploratory subset is defined by the joint policy because duplicate identities in split policies do not span both halves. In the [separate editing experiment](../revision_budget/DIVERSITY.md) the editors repaired just one of 191 unanimous failures. Those are different samples with different draws and readers. A direct claim about which intervention works better here requires a common set of cases.

## What did we lose on exact match?

Exact answers appeared in more panels under the mixture, yet the selected output matched the reference less often. There were 1,806 exact losses and 1,088 exact gains against two continued solvers. **1,529 of the losses returned another valid shortest route.** The other 277 returned a failure. Among the gains, 634 replaced a different valid route and 454 replaced a failure. An application requiring one specific solution should use exact agreement when comparing methods.

Reproduce this descriptive breakdown from the score flags after running the report.

```python
import numpy as np
from experiments.source_diversity.report import EVIDENCE, METHODS
paths = [EVIDENCE/"jobs"/"9735677"/str(i)/"selections.npz" for i in [17,53]]
def flags(path):
    with np.load(path,allow_pickle=False) as a:
        ids = a["choices"]
        return np.stack([np.take_along_axis(a[k],ids,axis=-1) for k in ("strict","exact")])
s,e=np.concatenate([flags(p) for p in paths],1)
for k in (1,3):
    lost=~e[:,0] & e[:,k]
    gained=e[:,0] & ~e[:,k]
    print(METHODS[k], lost.sum(), (lost & s[:,0]).sum(), gained.sum(),(gained & s[:,k]).sum())
```

## Actual cost and numerical checks

On one GH200 and batches of sixteen, the split mixture took 48.14 ms per maze, 0.16 ms above the two-continued baseline and 4.45 ms above joint execution. This is roughly 10% more time than the single joint model. These are synchronized throughput measurements over sixteen matched development blocks per anchor. Peak allocated memory was 1.84 GB for the two-checkpoint methods and 3.06 GB for joint execution of all eight starts. Incremental peaks were 1.69 and 2.90 GB. Smaller batches reduce activation memory. All three models and four readers were resident during this test. Independent deployment may use less memory.

For each anchor, the development check verified all initialization and noise partitions through 54 calls, including the final twelve paired updates, and every standalone reader and method combination. On test, changing from joint to split on the same weights changed 44 candidate grids across 131,072 slots and three returned grids across 65,536 decisions. It changed no returned strict, shortest or exact flags. All split methods shared the exact first four energies, scores, duplicate indices and grades.

[Job 9735677](evidence/allocation.psv) used 2,521 GPU seconds. No new training. The [19-file manifest](../replication/packages/diverse1.txt), [deployment signatures](evidence/jobs/9735677/seals.json) and [full report](evidence/report.json) accompany the [instructions](PLAN.md). Regenerate with `python -m experiments.source_diversity.report --out /tmp/replication.json`. Earlier training costs remain applicable.
