# Can two incorrect histories improve a fresh start?

Decision of 20 December 2026, before generator training. The frozen Maze
reader already selects nearly every available strict success on the preceding
experiment. Here the generator can change which complete answers exist.

## What is compared

Use the two frozen ordinary 12,000-update EBR checkpoints and the corresponding
9,600-update individual readers at seeds 17 and 53. Keep the four ordinary
answers at 42 descents and their distributions at 18, 30 and 42. A random cycle
of these four donors gives each of four new attempts two distinct sources.
Process the sources symmetrically. A two-layer transformer also sees the
input, a fresh latent and a role vector. It proposes four spatial fields and
selects one for each complete attempt. Add a tangent displacement with target
RMS 0.60 per board before the first of 42 ordinary descents. Retain all eight
answers. The fixed individual reader sees each grid, its input, energy and time.
The same initial draws, noise, cycles and ordering apply to every fit and
replay within a seed.

Train three equal-size generators. Paired sees both sources, single receives
the first twice, none receives zero records. The learned private prior is
always active. The paired fit sees both 70% of the time, only the left or
only the right 10% each, and neither 10%. Single has no source 10% of the
time. No generator receives labels or a task rule at deployment.

## Training

Use conditional_paths training rows [16384,65536), excluding the reader's
training rows. Reserve development rows [768,1024) for diagnostics. Never stage
test layouts for fitting. Cache rounded FP16 source probabilities and the
original complete answers and energies. Four layouts per update comprise two
source failures, one mixed set and one uniform draw, sampled with replacement.
Reported training rates therefore describe an enriched distribution.

Sample a field during training and use the highest logit for evaluation.
For each new worker, run a training-only ordinary twin with identical fresh
noise and future disturbances. A separate complete-answer evaluator provides
strict correctness labels. Utility equals selected strict success plus 0.5
times availability plus 0.125 times the fraction of correct new workers.
Replace each worker individually by its untreated twin and repeat selection.
The difference from full utility weights the sampled action log probability.
The final training objective adds this policy loss at weight .04 and subtracts
.001 times action entropy.

Grade all 42 steps by backpropagating from the endpoint using the native
inference forward values and the differentiable kernel's local Jacobians.
Average the mean complete-answer NLL and its soft minimum at temperature 4
before dividing by token count. Add .35 times mean intermediate NLL at steps
6, 18 and 30 with relative weights 1, 2 and 3. Use a valid new answer as its
own target, else the valid twin if available, else the nearest whole target
to the twin among the reference and valid sources. Distance is Hamming with
first minimum tie breaking. These labels enter only after the outcome exists.

Train all fits for 8,000 AdamW updates, betas .9 and .95, weight decay .01,
gradient norm cap 1, peak step size .00035, 400-step warmup then cosine to
10% of peak. Use only the final EMA with decay .995. Log development at 250,
2,000, 4,000, 6,000 and 8,000. Preflight checks replay, symmetry, post-cast
perturbations, endpoint-only gradients and finite training gradients.

## Held-out decision

Use a new audited 16,384-layout cohort excluded from every training,
development and earlier scoring split. Fix the new file hash before generation
of any predictions. Compare paired minus separately trained single on selected
strict success. Average paired layout differences over the two deployments
and resample whole layouts 20,000 times for a two-sided percentile 95%
interval, seed 27611. Require a positive lower bound and both individual signs
positive. Report the none control and ordinary policies with zero through four
of the initial attempts continued and the remaining places filled with fresh
starts. Require a gain against the strongest fixed and no-source rivals and
improved availability for a claim of useful generation. No tuning on this set.

For mechanism evidence replay the paired model with only left, only right,
neither and spatially displaced right records. The one-source interventions
duplicate the retained source. Match the displacement budget. Before ranking,
on all groups where the initial four fail, count paired-only successes for
the same recipient, reverse losses, and the factorial contrast both minus
left minus right plus neither. Report these as conditional diagnostics with
whole-layout resampling. A different perturbation can itself change a solution.
A performance win alone cannot establish composition of two deductions.

All deployment arms use 336 native descents and eight answers. Report extra
record reads, generation, deduplication, verification time and serial depth.
Compare physically timed standalone policies, including eight simultaneous
starts. The two-wave generator uses 84 serial descents. Charge training caches,
untreated twins, derivative replays and prior reader supervision separately.
