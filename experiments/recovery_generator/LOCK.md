# Temporary input priors for the second wave

20 December 2026. This is a separate architecture study. The earlier paired
generator forced a displacement on every starting token and graded one sampled
field per worker. On its enriched training schedule, many changed answers came
with both gains and losses. Early development on 256 layouts has little power.
Those findings motivate the present design and cannot confirm it.

## Solver and information

Keep the four original 42-step answers, their input, and categorical records
at 18, 30 and 42. Each of four new workers gets fresh noise and a random role.
Run it ordinarily through six steps. Observe its probabilities at 2, 4 and 6
and states at 4 and 6. A shared transformer makes two spatial queries. Each
can change the embedded input at at most 8% of positions, using a distinct
learned low-rank direction field and strength bounded by 1.5 times the
position's original embedding RMS. The action is identity, first field or
second field. The selected input persists for steps 7 through 18. Restore
the original input for 19 through 42. All eight complete answers are ranked
by the same frozen individual reader as in paired_generation.

Paired workers receive two distinct original histories according to a random
cycle. Private workers put their own early probabilities in both source slots.
Single workers repeat one earlier history. All have identical parameter shapes,
own observations and inputs. Train paired with 70% both, 10% left, 10% right
and 10% own-only. Single uses 90% one source and 10% own-only. The main rival
is private. A paired advantage over single is required for a two-source claim.
Labels, puzzle rules and simulated future responses do not enter deployment.

## Exact training credit

Cache and solver roots match paired_generation. Use the same frozen EBR and
9,600-update private reader for each of seeds 17 and 53. Train on rows
[24576,65536) of conditional_paths/train, drawing two all-source-failed, one
mixed and one uniform layout per update with replacement. Record cumulative
distinct layouts and maximum reuse. The 8,192 earlier cached rows are withheld
from this training. Show the first 128 all-failed and first 128 mixed among
them, plus the 256 natural development rows [768,1024). Previous studies have
exposure to these layouts. No diagnostic is a fresh test or selects a snapshot.

Run all three actions at the same native state with identical future noise
per worker. Enumerate all 81 combinations. Within each set of eight, recompute
duplicate handling and the actual reader choice. Utility is its strict success
plus 0.5 times strict availability plus 0.125 times the fraction of correct
new workers. Maximize its expectation under the product of the four action
distributions. Subtract the ordinary plan as an action-independent baseline.
This expectation is exact for these observed outcomes. Its gradient trains
the router. The fields themselves receive separate gradients.

For each active field differentiate all 36 remaining steps. Reuse the native
forward values and the graded kernel's derivative at the same input. Process
one field's graph at a time, then propagate both field gradients to the
shared network. Match each untreated tail by Hamming distance to a whole
verified answer in the group of all outcomes plus the canonical reference,
including the untouched answers. Ties use the first. A valid acted endpoint
is its own target. End loss combines 25% mean and 75% soft minimum of
summed NLLs over the eight active worker alternatives, at temperature 4,
normalized by token count. Early NLL at 12, 18 and 30 has weights 1, 2 and
3 before normalization. Encourage either query to locate disagreements
with its coherent target that persist from 6 to the untreated endpoint.
This last supervision is balanced binary cross entropy on the pooled priorities.
The total is endpoint plus .30 early loss, minus .15 expected utility, plus
.015 localization loss and minus .001 action entropy.

Train 6,000 AdamW updates with betas .9 and .95, weight decay .01, norm clip
1, 300 warmup steps to .00035 and cosine decay to 10% of peak. Use only the
last EMA with decay .995. Log development at 250, 1,500, 3,000, 4,500 and
6,000. Preflight checks both endpoint gradients, exact discrete credit,
actual post-cast support, source isolation and mixed-action replay.

## Decision

On a new, disjoint, audited 16,384-layout sample, the primary comparison is
paired minus separately trained private in selected strict success. Fix the
evaluation manifest before any scoring. Use matched noise and all layouts.
Average the two fitted differences within layout, bootstrap 20,000 whole-layout
resamples with seed 27611, and require a positive 95% percentile lower bound
and both seed effects positive. Report gains and losses, official shortest,
reference exact, availability and selection misses. Require improved availability
and gains over the strongest fixed allocation and unconditioned generation
before crediting a useful new search method. Evaluate zero through four
continuations with all remaining places filled by fresh starts. Keep scoring
and the 336 descents matched. Measure the extra observation, routing and
selection costs and serial depth separately, including simultaneous starts.

Replay the paired model with only either donor, own records alone and a
displaced second record. On groups where all four old attempts fail, compare
the same new worker under each replay before ranking. Report both-only rescues,
reverse harms, signed conditional contrasts and the factorial interaction.
An interaction alone does not establish that the model combined useful facts.
Separately report opportunity under all action choices on diagnostic panels.
This hindsight upper bound is unavailable at inference.
