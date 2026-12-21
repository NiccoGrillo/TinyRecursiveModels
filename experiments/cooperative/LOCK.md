# C3 · Revising a live solver using intact attempts

**Question.** Does a recipient that can consult four completed attempts return a better solution than one with access to a single attempt or just its own history? C3 tests this under joint training of a controller and the recipient's energy model. The [earlier single-donor result](../recovery_generator/evidence/one_source.json) was exploratory. This study shares its generated Maze setting and extra route supervision. Keep it separate from the [standardized Maze-Hard comparison](../robustness/NORMALIZED.md).

## What is available

The local training and development CSV digests match [the cache specification](../paired_generation/pg_cache.py). [Fit 17](../paired_generation/evidence/jobs/9702898/done.json) and [fit 53](../paired_generation/evidence/jobs/9702899/done.json) each cover four frozen 42-step starts with half-precision probabilities at steps 18, 30 and 42. Preserve the separately saved winners decoded before rounding. Validate each shard, [continued solver](../conditional_paths/branches.py) and reader against its receipt.

| Training rows, zero-based | Layouts | All four fail, fits 17 / 53 | Mixed, fits 17 / 53 |
|---|---:|---:|---:|
| 24,576 through 65,535 | 40,960 | 1,519 / 1,358 | 3,367 / 3,064 |
| 16,384 through 24,575, diagnostic only | 8,192 | 283 / 257 | 659 / 607 |

Each [fit](c3train.py) uses 6,000 AdamW updates. Draw two all-failed, one mixed and one uniform layout per update, with replacement. Peak rates are 0.00035 for the controller and 0.000003 for the energy layers. Warm up for 300 updates, then decay by cosine to 10% of peak. Evaluate only final exponential moving averages with decay 0.995. Record distinct layouts and maximum reuse because the hard training pool is small. Prior studies examined the diagnostic rows and development split. Neither can confirm the result.

## Six matched fits

Train all three arms separately for each seed, matching initialization, noise, roles, training rows, optimizer schedule and trainable layers within seed. Freeze the four original EBR attempts and retain their answers unchanged. Four fresh recipients have trainable energy layers and fixed embeddings and decoder. Each recipient consults the [controller](controller.py) at steps 6 and 24 using its own probabilities at 2, 4, 6 and then 20, 22, 24. Temporary fields change the input during steps 7–18 and 25–30. The [recipient](rollout.py) finishes at step 42 with the original input restored.

| Arm | Additional evidence at each read |
|---|---|
| Linked | Four intact donor histories with learned weights per head and an option to ignore them |
| Single | One donor repeated in all slots, fixed across both reads and balanced across recipients |
| Private | The recipient's own observations repeated in all slots |

The [training objective](credit.py) chooses a nearest verified whole answer from the reference and valid proposals. It combines recipient losses, a smooth minimum when all donors fail, intermediate supervision and extra weight for workers whose removal affects selection or availability. These labels depend on each arm's proposals. All arms use the same rule and have identical access to supervision. No validity flags, future outputs or target-derived masks enter a deployed worker.

Use the [frozen energy-free reader](../revision_budget/EVALUATION.md) from job 9712073, matched to the fit seed, trained for 9,600 updates. Rank all eight final grids at the early clock and retain the first occurrence of duplicates. This excludes arm-dependent energy calibration. Check exact unguided replay at initialization, nonzero terminal gradients to both interventions and the recipient energy layers, unchanged donors and private independence from donors.

The [evaluation](evaluate.py) includes native retries with both waves using the frozen solver. Three diagnostics reuse the trained linked model with guidance disabled, donor identities partially shuffled across positions, or probabilities averaged across donors. These measure sensitivity to changed inputs. Count 336 EBR descents and two guidance calls per guided recipient, with 84 serial descents for two waves. Include both waves, guidance and selection in synchronized batch timing. The pairing script always executes both waves.

## Fresh evaluation

From the repository root, [fresh.py](fresh.py) prepares 32,768 generated 30 × 30 mazes with seed 62092117. Keep sampler order and every shortest-route multiplicity. Independently validate the reference with reverse breadth-first search, at least 110 vertices and down-left-right-up tie order. Reject any repeated wall layout under rotation or reflection, including overlaps with the [24 historical files](../robustness/maze_generate.py) and the 4,096-row challenge. These cover 295,960 distinct prior wall layouts.

```sh
python3 -B -m experiments.cooperative.fresh ../ph-energy/cooperative/c3-eval --workers 4
python3 -B -m experiments.cooperative.fresh ../ph-energy/cooperative/c3-eval --verify
```

Keep this directory outside training. Stage only `fresh.json` and the input-only `questions.bin` for inference. Reserve `test.csv` for grading after sealing predictions, scores and choices. For zero-based global batch index j with batch size 16, draw donors at 231000000 + 1000000 × fit seed + 100 × j. Draw recipients at offset 20, then add 7 and 8 for their two noise streams. Never restart numbering across shards.

## Decision and limits

Measure paired returned strict success on every layout, requiring a shortest route with every other token preserved. Compare linked with single first and then with private in fixed sequence. Report both regardless of outcome. Require positive effects in both fits and a positive lower bound of a two-sided 95% interval from 50,000 whole-layout bootstrap draws retaining both fits. A failed first comparison leaves the second descriptive. Report gains, losses, reference exact, availability, missed selections, rescues and harms. Require improved availability to claim better generation.

The [earlier paired outcomes](../recovery_generator/recovery_report.py) give a standard deviation of 0.0657 after averaging one-donor minus private differences within layout. At similar dispersion, a single two-sided 5% test has approximately 80% power at 0.102 percentage points for 32,768 layouts. The joint decision is stricter. Estimates condition on two related solver fits. A positive result would establish value from access to several histories. Distinguishing consensus from spatial linkage, or crediting the second intervention or joint adaptation individually, requires further matched training controls.


## Fixed recipe and scope

Locked 21 December 2026 before running the fits. The two-wave split keeps four unchanged attempts available if the new controller makes a mistake. That protects coverage. The reader can still select a worse answer. A null message, a small write or a new direction can implement preservation, local revision or exploration. These are possible behaviors of a continuous controller. There are no explicit mode labels or penalties for agreement. Neither two waves nor four recipients is claimed optimal.

Use the released EBR Maze model after the original [12,000-update plain continuation](../prefix_memory/README.md) for seed 17 or 53. Obtain donors from the matching frozen solver. At every site, encode the three categorical snapshots by the final probability vector and two changes. The recipient uses early states and changes, a fixed per-attempt random vector and a learned round embedding. Four heads each weigh whole source records using a spatial summary of the source and of the recipient. Each head uses the same weights across all positions when reading aligned local features. A learned residual field touches at most 72 of 900 positions per recipient per round, with RMS capped at 1.5 times the site's original embedding RMS. Each round starts from the original embedding. After each intervention the latent state continues without resetting. The final 12 descents receive only the clean input. Different workers never see training scores at inference.

Train through all 42 recipient steps using the native forward state and a derivative replay at the same state and noise. Freeze the decoder and embeddings. On a given layout let E be the sum of negative log probabilities across the 900 tokens of a worker's nearest valid target by Hamming distance. Use the reference first on ties, then original candidates and then recipients. At the final step take mean E across four workers. When the four originals fail, replace 65% of that mean by a smooth minimum, −4 log mean exp(−E/4). Add mean E at steps 18 and 30 with coefficients 0.05 and 0.1 against the same target. In addition, average weighted final E across the workers. Add 0.5 to a worker's weight if removing it loses the only valid proposal, 0.5 if removing it loses a correct selection, and 1 if removal restores a correct selection. A correct worker reinforces its own path. A harmful worker gets a stronger correction. This is a supervised proxy. Candidate validity, discrete choices and targets are detached.

Clip the two gradient norms separately at one. Use AdamW with betas 0.9 and 0.95 and weight decay 0.01. Log the EMA during fitting on 256 development layouts and 128 originally failed and 128 mixed diagnostic layouts using fixed draws with and without guidance. The enriched mix is deliberately unlike natural prevalence. A training step samples four layouts with replacement. All claims use final weights at step 6,000. Use one single-GPU job per arm, two serial seeds, nine hours maximum with an early stop guard and resumable checkpoints every 250 steps. A time limit is a resource interruption, never a reason to compare partial fits.

The [C2 prototype](../normalized/REVISION.md) remains a separate untrained proposal for editing final answers. This experiment evaluates a different mechanism inside the solver. Its strongest direct comparator is equally trained single-history guidance at the same schedule. It cannot establish that two interventions beat one, that four histories beat equally trained averages, or that the architecture transfers to original-data training. For native and private the two-wave script also executes serially to preserve paired random draws. Report measured depth 84 for this script and potential parallel depth 42 for independent solves.
