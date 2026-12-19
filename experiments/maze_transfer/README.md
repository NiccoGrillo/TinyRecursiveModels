# Does the serial gain survive a new test?

[Research notebook](../../docs/parallel_hypotheses/notebook.pdf) · [Decision fixed before generation](LOCK.md) · [How to reproduce](REPRODUCE.md) · [Parent study](../alternative_descent/README.md)

A result from a failed architecture comparison deserves a separate test. At the shorter clock on 808 Maze-Hard puzzles, the continued serial solver matched the reference on 89.29% of attempts versus 87.75% for the released Energy-Based Reasoner (EBR). That was one fitted model and one secondary endpoint. Even the best explanation was unclear. Extra practice might have helped. Alternatively, the model might have learned to recover from distorted initial guesses. The previously used test mazes cannot decide a new hypothesis independently.

## One change to the same training program

Start with the same released network and spend the same 8,000 optimizer updates on the original 1,000 training mazes. Keep the data order, repeated IDs, noise streams, number of update steps, ramp losses and final averaged checkpoint choice identical within training seed. For 8 of 24 new trajectories the intervention solves a short initial stretch in a random orientation and maps its hidden board back. One of eight orientations is the identity. The matched control does the same steps in the original orientation throughout. Both train against the original answers only. Neither sees a transfer example during training. All models solve normally at test time.

We reuse the first disrupted-prefix fit at seed 17 and repeat it at seed 53. Both plain continuation fits start from the original release. Every method receives five starts, each with 168 steps, and reads five final energies. Only the lowest-energy answer counts. Each of the two random draws uses an independent set of five starts, paired across all five models. The release runs once per draw. There are five evaluations, 25,600 sets of five starts each, and 107,520,000 core steps in total. The solver receives all 900 input tokens. It sees neither routes nor distance information.

## Why this test can separate two kinds of progress

[Independent validation](evidence/validation.json) verified the labels and rejected any wall-pattern overlap with both official splits and the generator development sample, even after rotations or reflections. The 12,800 fresh puzzles average 114.99 route vertices and 37.26% walls, close to the training file's 115.06 and 37.07%. They come from an [independent generator](GENERATOR.md). They establish no new official benchmark score.

All 12,800 have multiple shortest routes. The smallest number is 48. A solver could learn to prefer the reference direction at a fork while finding no additional valid routes. The **primary** score requires the exact reference board, including its directional tie preference. **Strict shortest** accepts any shortest route if all other cells remain intact. The verifier runs after all predictions. No uniqueness subgroup is available here.

Two identities guide the descriptive analysis. Exact accuracy equals strict-shortest accuracy minus the frequency of other strict shortest answers. It also equals the frequency of having an exact answer among the five attempts minus the frequency of passing one over. A gain in selection can coexist with a change in which answers are available. These counts alone cannot isolate a causal change in the energy function.

## Prior predictions and decision

The lead expects ordinary continued training to explain a substantial share of the earlier exact gain. An independent reviewer expects less progress in strict shortest routes than in matching the preferred reference. To support direct improvement from disrupted starts, first clear the release and then the matched plain solver with the same rule. Require a positive lower bound of a two-sided paired 95% interval and a positive point estimate for each of the two training seeds. Include every estimate even if the second comparison remains descriptive.

Intervals resample 12,800 layouts with replacement 20,000 times. Average draws and then fits within each layout. Raw matched wins and losses count repeated observations. They are useful for diagnosis but are dependent. Two fits cannot estimate the population of training outcomes precisely. Both also descend from a single released checkpoint. No result here demonstrates learned communication.
