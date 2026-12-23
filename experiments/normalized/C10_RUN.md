# C10 · Learned changes to four of eight attempts

23 December 2026 · [Frozen protocol](C10_LOCK.md) · [Job snapshot](evidence/c10.json) · [Interactive notebook](../../docs/parallel_hypotheses/results.html#next)

## Why try this now?

[C9](C9_RESULTS.md) found more strict solutions on average by combining two roles. It also weakened individual trajectories and made selection harder. Across its three training seeds, mixed C9 gave the reader 17,441 strict opportunities in 18,000 decisions. It recovered 16,518 of them (94.71%). The corresponding original EBR recovered 8,537 of 8,640 (98.81%). C10 keeps the original solver intact and asks whether small learned changes to the other four trajectories add solutions. The reader sees all endpoints scored by the original energy function within C10. This removes one source of incompatible energy scales. It does not ensure calibration.

The architect and critic considered training another full solver, jointly learning a controller to branch or kill trajectories, and learning a persistent change to the energy update. The first is a useful performance target but doubles solver storage. A controller trained against the current reader risks favoring the same mistakes and would change both generation and allocation. We chose the persistent change first. A separate experiment tests when to stop applying it. Small latent movement can mean either a promising path or a confidently wrong one. The matched random policy checks whether the stability signal adds value.

[BatchEnsemble](https://arxiv.org/abs/2002.06715) shares weights using member-specific rank-one factors. [COMPASS](https://arxiv.org/abs/2311.13569) conditions a policy on a continuous strategy space in combinatorial optimization. [POMO](https://papers.nips.cc/paper_files/paper/2020/hash/f231f2107df69eab0a3862d50018a9b2-Abstract.html) exploits multiple starts in structured problems. Those studies motivate controls for parameter sharing, strategy codes and starting conditions. They do not establish that our changes yield useful complementary Maze-Hard solutions.

## Experiments on Isambard

| Job | Variant | Question |
| --- | --- | --- |
| 9898632 | Static | Does a learned, input-independent change help even when all four extra attempts share it? |
| 9898634 | Board | Does conditioning that shared change on the maze help? |
| 9898639 | Codes | Are four distinct changes useful without seeing the maze? |
| 9898644 | Slots | Can four maze-conditioned changes improve strict coverage and returned accuracy? |
| 9899059 | Evaluation | Compare final generator EMAs, original sampling, two-solver controls and protection policies. |

All use one GH200. Slurm confirmed nine-hour limits per fit and a four-hour evaluation waiting on the successful completion of all four fits. Pending jobs count toward the five-request cap. The [training code](c10_train.py) checks the source, split, frozen weights and training stream. It keeps native parameters differentiable for EBR’s derivative checks but excludes them from AdamW, clipping and the generator moving average. Each stage ends with a native weight identity check and a generator receipt. The saved optimizer file alone cannot reproduce a mid-run restart.

The [generator](c10_model.py) changes the two attention and two feed-forward outputs inside EBR's scalar energy. Its input is the maze or a constant field plus coordinates, and a query identity. There is no route checker or communication between attempts. Different query signs are imposed by design. The learned basis and magnitudes must prove useful on top of ordinary sampling. The additional training cost and adapter latency must be counted even though the number of descents is unchanged.

## Matched reference from the previous experiment

These figures come from the [seed 17 controls in C9](evidence/c9_results.json). They are the replay checks for C10. Each deployment gives the same frozen seed 17 A3 local reader eight attempts of 42 steps. Three noise draws on 1,000 public test mazes give 3,000 decisions per partner. The second row pools the two possible partners, seeds 53 and 107.

| Source of attempts | Strict found | Strict returned | Retrieved given available | Reader misses | GH200 ms / maze |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eight from EBR 17 | 2,867 / 3,000 (95.57%) | 2,824 / 3,000 (94.13%) | 98.50% | 43 | 45.59 |
| Four from EBR 17 and four from another solver | 5,856 / 6,000 (97.60%) | 5,745 / 6,000 (95.75%) | 98.10% | 111 | 45.59 |

The published EBR schedule uses different depths and selection. Here the original split and backbone are standardized, while the 8 × 42 deployment is our matched experiment. The same test layouts have been used for earlier development. One generator fit per condition separates design questions, leaving replication across solver seeds for later.

## How to read the evaluation

1. Verify [job receipts](c10_snapshot.py), source hashes, the frozen original weights and both numerical control replays. A changed control suspends claims. The [deployment](c10_live.py) regenerates both groups for each live comparison and charges the reader. Measure latency differences against the replayed baseline on that GPU. Other resident models make peak memory unsuitable for standalone memory claims.
2. The [scorer](c10_score.py) seals every candidate, choice, protection mask and early native readout before decoding test answers. The strict metric requires a shortest route with all other cells intact. A different valid route earns full credit. In [paired statistics](c10_stats.py), read `rates[policy].strict` and its `readers.local` entry. The first counts availability among eight. The second reports returns across all decisions, misses and retrieval conditional on availability. Use `contrasts.slots_vs_original.strict` for the primary comparison. Keep the two 95% intervals separate.
3. Decompose the net change in returned solutions into newly available solutions actually retrieved, displaced solutions previously retrieved and reader switches when both groups had a solution. Compare the constant-energy replay and the same reader on the same eligible mazes before attributing a loss to ranking.
4. The [additional diagnostics](c10_diagnostic.py) compare Slots directly with Board, Codes and mismatched context. Inspect `deployment.codes` for signal surviving BF16. The repeated-query versus cyclic comparison uses every one of the same sixteen auxiliary proposals once per side, grouped into four decisions with four unchanged starts each. It tests complementarity without rewarding stronger individual proposals. Each decision still offers eight grids.
5. The [protection test](c10_roll.py) changes which attempts get the learned update. The first protected auxiliary trajectory stays native for all 42 steps. The second continues from its state at step 21, without a rewind. Check `diagnostic.late` for attempts unsolved at step 7 or 21 that would have solved at 42 without intervention. A lost attempt matters most when no other attempt replaces it. Report stability versus random, delayed onset and always-on modification. This test neither prunes computation nor trains a routing policy.

## Reproducing the requests

Use the verified [A3 source](evidence/q1.sha256) in `$base/q1`. Set `$stage` to a new private directory. From the repository root run

```bash
src=experiments/normalized
bash "$src/c10_stage.sh" "$base/q1" "$stage/c10fit1"
bash "$src/c10_stage.sh" "$base/q1" "$stage/c10score1" "$stage/c10fit1"
for tag in c10fit1 c10score1; do
    cmp "$stage/$tag/hashes.txt" "$src/evidence/$tag.sha256"
done
```

The [fit manifest](evidence/c10fit1.sha256) and [score manifest](evidence/c10score1.sha256) were verified on Isambard. The original requests already exist. For a new campaign use fresh tags under `c10/src` in the normalized project with the same container and the [submission script](c10_submit.sh). Give one arm per fit. Pass the four fit IDs to the scorer in table order separated by colons. Training uses the A1 training bundle and seed 17 job 9772335. Scoring additionally reads EBR fits 9772336 and 9772337, A3 job 9787808 and the held-out CSV. Keep weights and per-maze data on the cluster.

For reporting, run `c10_snapshot.py` from the normalized root and copy its scalar output to `evidence/c10.json`. Only after verification copy the unchanged aggregate into `evidence/c10_results.json`. The [notebook builder](../submission/atlas/brief_c10.py) checks training, scoring and deployment digests before showing the new table.
