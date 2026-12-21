# Can decoder confidence already rank the same EBR grids?

**Prelaunch addition for native2.** The original [replay](README.md) fixes
the energy and reader comparisons. Before any replay submissions, we add
secondary comparisons with seven deterministic rules. They use the same
decoded outputs and the same frozen cohort. The layouts and earlier
allocation outcomes were already studied. No result from this supplement
can change the original comparisons or acceptance criteria.

## Why this matters

In the [first Sudoku study](../grid_reader/OUTCOMES.md), mean confidence
already chose a correct board whenever one was available. Energy ranking
alone cannot tell us whether the EBR decoder also provides that information.
We compare the same confidence and agreement summaries used for the
[FPRM transfer](../family_transfer/PLAN.md), where available, and add entropy.
There is no training or per-solver calibration.

## Frozen choices

At each of steps 42, 84 and 168, evaluate only the eight starts at that
clock. Also evaluate all 24 together. Read the six raw logits at every
cell from the decoder calls already needed to obtain the original guesses.
The highest logit still determines the emitted token. Compute StableMax
in float64, using 1/(1−z+10⁻³⁰) for a negative logit z and 1+z otherwise,
then normalize across all six symbols. This matches the EBR loss transform.
For probability summaries average only over original input spaces. Include
every cell for whole-grid comparisons. Never edit an answer.

| Rule | Quantity maximized |
|---|---|
| mean | Mean probability of the emitted token |
| logmean | Mean natural log probability of the emitted token |
| weakest | Lowest probability of the emitted token over input spaces |
| entropy | Negative mean entropy, summing p log p over six tokens per cell |
| mode | Count of identical complete grids, including the candidate |
| medoid | Negative sum of whole-grid Hamming distances to the eligible grids |
| consensus | Mean log probability of the proposal's symbols under the arithmetic mean of the eligible distributions |

Use the highest mean confidence among maximizers, then the earliest
eligible global slot. Agreement measures count occurrences with their
original multiplicity. The earlier energy-tiebroken mode in the
[reader challenge](../reader_challenge/PLAN.md) is a different control.

Report all seven rules against the reader and energy on each pool. Use
strict success, supplied shortest-path flags and exact reference agreement.
Give overall success, overlooked cases and performance on mixed pools
containing both correct and wrong grids. Keep released and continued
solvers separate. Pair the four reader deployments with the same control
decision per stream and layout. Follow the main analysis with 20,000
resamples of 512 complete batches at seed 27611. The intervals are
descriptive. No new superiority gate or policy selection is added.

The early and full reader decisions must reproduce prior continued-solver
choices and returned grids byte for byte. The reader scores for 84-only
and 168-only controls are retrospective slices of the saved full-bank
scores. Each candidate is scored individually with its original time
indicator. Recompute duplicate filtering among that clock's eight grids.
The full-bank arithmetic can differ from a standalone eight-grid call.
These slices and all confidence comparisons have no separate timing claim.

## Audit

The [observer](confidence.py) returns each original decoder tensor and saves
its logits only for the current batch. No extra solver step or random draw
occurs. Match the packed argmax against every recorded grid. On development
also compare observed and unobserved rollouts, including energies, both
reader scores and every choice. Check log probabilities against the
frozen EBR loss function. The four standalone timing policies use the
original decoder directly. Collection time includes the supplement.

Each confidence.npz contains float64 ranks and pooled arrays with shape
(8192,7,24). The controls follow the table order above. Each consecutive
block of eight in ranks uses only its own clock. Pooled scores use all
24. The first four controls depend only on a single candidate and must
agree bitwise in both arrays. The uint8 choice array has shape (8192,4,7)
and uses global indices. Its pool order is 42, 84, 168 and all clocks.

Each confidence.json binds its auxiliary SHA-256 digest to the solver,
input table, source files, sealed selections and private grids. Save
the four receipt hashes together in confidence_seals.json before opening
the answers. The main [CPU audit](report.py) also verifies these records
and includes a separate confidence section in its output.
