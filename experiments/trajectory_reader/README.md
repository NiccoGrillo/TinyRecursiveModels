# Read the history of nine attempts and propose a tenth

[Notebook, pages 12–14](../../docs/parallel_hypotheses/notebook.pdf) · [Decision](LOCK.md) · [Learning data](DATA.md) · [Reproduction](REPRODUCE.md)

The [earlier interacting solver](../alternative_descent/README.md) traded independent reasoning steps for two brief rounds of communication. It ended with fewer sets containing a correct answer. At its final merge there were 318 repeated cases without a single correct answer among the fifteen incoming guesses. No such set ended with an exact answer. We need to preserve the ability to reach solutions while teaching the network to create one from more than a single attempt.

## The simplest rival is quite strong

Five independent starts of the released EBR and five starts of its serial continuation, 168 ordinary steps each, produced at least one exact answer 94.00% of the time on 808 already observed mazes averaged over two assignments. That is an [exploratory upper bound](../alternative_descent/evidence/mixed_pool.json). Even with a correct answer available, a judge has to recognize it. Raw energies from different checkpoints can have different scales. We train a shared neural judge on complete predictions. Let it see every answer.

## A learned new candidate

Use the first five continued starts and four released starts. Keep every final answer. Save eight snapshots of the per-token probabilities and predictions inside each attempt, so the trajectories can be replayed as training data. The [reader](reader.py) gets the original board, the guesses and how they changed.

At each time and location, the record comprises the six probabilities, the six-way one-hot vote, that vote minus the group mean, and the change in probabilities for that particular attempt. The first change is zero. A shared map gives 48 features. A learned weighted average over locations summarizes each attempt. Local and summary projections provide a 32-dimensional key and value for each attempt at each square.

One 128-dimensional working vector per position starts from the input embedding. At each time add a quarter of that embedding and a learned time code. A 32-dimensional query reads the nine records at that position, with an additional learned key for a zero-valued alternative. The latter gets an additive log(9) prior so it has half the probability when all dot products agree. Add the projected message to the working vector. Two shared four-head attention blocks with two-dimensional rotary positions exchange information across the board. Apply layer normalization and predict the token. The next round queries records using this revised memory. The final argmax at every position forms a tenth candidate.

An illustrative failure for any whole-answer selector has two guesses 100 and 010 at three sites, with target 111. Reading one position from each gets only 110. A further predicted token can supply the last 1. This is possible in the architecture. A real case would still require an intervention to attribute it to combining specific guesses.

## Selection and training

The [judge](ranker.py) reads each complete hard guess, the question, per-position token frequencies and support for that candidate's choice. Its two 64-wide blocks combine local convolutions, global attention and feed-forward layers. A learned weighted average of local quality is penalized by a smooth maximum of predicted token error. The same network scores every option. Repeated answers from independent attempts count as votes. The reader's answer can affect these votes without being selected. The forbidden replay leaves the votes and scores in place, then takes the best of the first nine.

For the judge the [trainer](train_reader.py) optimizes the negative log probability mass assigned to correct answers, plus half-weighted balanced binary losses on whole-answer correctness and token errors. If all answers are wrong, there is no ranking term. The synthesizer receives no feedback through that judge. Instead it gets token cross-entropy throughout the full eight-step recurrent computation with added weight on errors and disagreements. The terminal loss has weight one. Earlier rounds share a weight of one half, proportional to their one-based indices. The two teachers stay frozen. A matched endpoint-only reader repeats the final record before computing changes, so earlier states are inaccessible. An input-only reader sets every message to zero. Both get the same token supervision.

## What came from related work

* [PaCoRe §§2.1–2.2](https://arxiv.org/html/2601.05593v1#S2.SS1) and its [implementation](https://github.com/stepfun-ai/PaCoRe#inference-pipeline) learn synthesis from completed parallel attempts. [Recursive Self-Aggregation §3](https://arxiv.org/html/2509.26626v1#S3) recursively combines sampled sets of answers. Here the reader takes time-indexed spatial records and the original guesses remain eligible alongside its own. We need the endpoint-only control precisely because reading completed answers could be enough.
* [Dynamic-Width Looped Transformers §§3.2–3.3](https://arxiv.org/html/2612.14915v1#S3.SS2) exchange information among evolving slots. Here the frozen attempts never receive a message. The recurrent computation is in a separate reader. This preserves the nine guesses by construction and guarantees nothing about which one wins.
* [Flow Reasoning Models §3](https://arxiv.org/html/2606.29150v1#S3) motivate learning from the model's own errors. [Draft Refinement §3.3](https://arxiv.org/html/2610.26542v1#S3.SS3) motivates a strong learned ranking rival. Our judge gets the full candidate and the votes. Its training examples come from intact or partially completed predictions in different orientations.
* [Energy-Based Reasoners §4](https://arxiv.org/html/2611.08977v1#S4) reports a difficulty learning from extra trajectories with limited Maze data. The [Maze extension of CRAM, Appendix F](https://arxiv.org/html/2611.17309v1#A6) is a strong task-specialized comparator with explicit neighborhood structure and a goal source. Neither those structural rules nor a search-based route check enter our solver. The two generated transfer evaluations do not establish an official benchmark ranking.

## Review decisions

The independent designer recommended training on out-of-fold histories from five fresh teachers. That would supply natural errors and avoid the upstream teachers' exposure to the same 1,000 training examples. The competing proposal uses the existing models to generate plausible failures through rotations and incomplete attempts. We chose the latter to test the full reader now. The danger is learning only an orientation preference or an artifact of truncated trajectories. Keep the former as a materially different approach if the mismatch is decisive.

A critic found that sampling the same cached trajectory repeatedly could teach a false relationship between multiplicity and correctness. We changed the training set to ten independent native samples per solver, sampling distinct attempts. A second objection was that apparent synthesis could reflect a changed vote. We added both the nine-alone and the forbidden-tenth comparisons. The shuffled replay circularly shifts the attempt order differently at each time, ending in the original order. It retains all within-frame information and breaks the changes attributed to particular paths. Any sensitivity to this intervention could also reflect unusual input differences.

A fair comparison must charge all nine or ten recurrent solves, the eight observation reads if used, the reader and the judge. Cache sharing is for paired accuracy evaluation. The [timing code](score_reader.py) recomputes full policies on training inputs. It does not treat the trajectories as free.
