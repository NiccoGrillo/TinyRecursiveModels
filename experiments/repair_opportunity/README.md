# How much can two failed answers supply?

This is a retrospective diagnostic on the [previously scored Maze archive](../history_control/OUTCOMES.md). It uses the official task definition offline to bound possible repairs. No model executes and no new test is opened. Do not feed the resulting distances, labels, or graph into a deployed solver.

## Count the right opportunity

The archive has two frozen solver fits on the same 16,384 layouts. Restrict attention to step 42. For 1,121 of the 32,768 solver–layout records, the first four proposals are all wrong under strict shortest-route scoring. The next four ordinary attempts solve 334 of these. These [known counts](../history_control/evidence/headroom.json) provide a check on row order and an empirical rival. All comparisons below concern **availability** before answer selection. A fitted system must also return a correct answer.

For an input \(x\), let \(Y(x)\) be all shortest routes preserving every non-route input symbol. For a set \(D\) of proposed grids define

\[
 d_D=\min_{y\in Y(x)}\sum_i [y_i\notin\{g_i:g\in D\}].
\]

* With a single source this gives its distance in changed squares to the nearest correct answer. The best single source among four is a hindsight reference.
* For two sources, \(d_{AB}=0\) permits a correct answer by choosing a source at every position. Because both proposals failed, every such answer must include at least one A-only and one B-only symbol. If \(d_{AB}>0\), even a perfect selector over the two sources at every square must supply new symbols.
* With four sources, a positive distance proves every shortest route requires a symbol missing at that location from **all four** answers. This statement concerns the decoded grids. Their latent states or probability histories may still contain useful information.

An example clarifies the difference from a path union. On a four-by-four open board, put the start and goal at opposite ends of the top row. A marks the first intervening square and B marks the second. Both also mark the same square in the bottom row. Their union contains a shortest route. No mixture can erase the stray mark. The union test passes and the true distance is one.

## Exact computation

A breadth-first traversal gives distance from the start. Walk backward from the goal through neighbors one distance closer to the start, preserving just the vertices on shortest routes. Every directed path through this graph gives one strict answer. A chord between nonconsecutive route vertices would shorten the path. Thus each shortest route is a simple chain, and every distinct route gives a distinct marked grid.

Define \(c_i(v)\) as the indicator that symbol \(v\) is absent at square \(i\). Begin with the cost of the unmarked input, \(\sum_i c_i(x_i)\), including walls, start and goal. When the path visits an interior square, add \(c_i(\mathrm{path})-c_i(x_i)\). Taking the minimum over incoming paths in distance order gives exactly \(d_D\). Negative increments cause no difficulty in this acyclic graph. All counts of tied minimizers use arbitrary precision integers. The work per cost vector is linear in vertices plus neighboring edges, apart from integer bit complexity.

For each pair the program also minimizes \((L+1)d_{AB}(y)+H(y,A)\), where \(L=900\) and \(H\) counts differing symbols. The multiplier makes the first objective lexicographically dominant. Subtracting \(d_{AB}\) from the tie-breaking distance counts the minimum number of B-only symbols needed among minimum-invention answers. Reversing the parents gives the other bound. Different solutions can attain the two directional minima.

## Read the numbers

| Key in summary.json | Interpretation |
|---|---|
| four_fresh | Actual successes in attempts 5–8, given attempts 1–4 failed |
| first_vote, four_votes | Plurality of the first four answers at each square. Break ties in ascending energy order, then rotate that ordering to obtain up to four drafts |
| path_union | For some pair, at least one shortest route has every path mark supplied. This ignores every off-route error |
| any_pair, pair_01 | Copy-only feasibility with the best of six pairs or the fixed first two |
| expected_cycle_oracle | Expected cases admitting any supported solution over a uniformly random cycle of four pairs. Enumerate the three possible undirected cycles |
| expected_uniform_crossover | Expected cases solved by four independent fair per-square crossovers on that same random cycle |
| pair_only, fresh_only | Best-of-six feasibility exclusive of ordinary width, and vice versa |
| canonical_pair | At least one pair covers the entire recorded reference. Other shortest routes can also be correct |
| four_way_only | All four sources together suffice, while every pair fails. Three might suffice |
| novel_needed | Every strict answer requires a symbol absent from all four at its position |
| gap_to_best_single | Reduction in unsupported symbols relative to the closest single parent. Reusing the second parent's token is free here, even if it changes the draft |

For a pair disagreeing at \(h\) positions, a fair crossover is uniform on \(2^h\) distinct grids. If the pair supports a valid answer, divide the number of minimum-cost paths by \(2^h\) for exact success probability. Otherwise the probability is zero. Combine the four independent probabilities within each cycle before averaging across cycles. The summary reports expected **counts**. The first four and next four use the same archived puzzles throughout. There is no assumption of independence between solver fits.

These are useful falsification tests. If the four-edge oracle falls below four fresh attempts, a copy-only system using this assignment cannot match their conditional availability in expectation on this draw. Even a high oracle ceiling may require highly coordinated decisions. A learned model would still have to beat a separately trained single-parent correction model, the ordinary width control and the model that simply repeats its own solution attempt. Test on disjoint data after fixing those choices.

## Connection to prior work

[Eremeev and Kovalenko, Definition 2](https://arxiv.org/pdf/1307.5519#page=5) formalize optimal recombination with two feasible parents. [Deep Neural Crossover, §3](https://arxiv.org/pdf/2403.11159#page=2) learns a sequential choice of parent at each coordinate. Here both parents are infeasible and the diagnostic measures the minimum number of positions where copying must fail.

In recurrent reasoning, [Dynamic-Width Looped Transformers, §§3.2–3.4](https://arxiv.org/pdf/2612.14915#page=6) communicate across latent slots before a local readout. [Input-Conditioned Search, §3.1](https://arxiv.org/pdf/2610.18547#page=4) runs a frozen reasoner on tentative assignments or restated inputs. Neither mechanism is bounded by the symbols in two decoded grids. A repair model could also generate fresh symbols, for example by training on a coupling between a real failed draft and a correct answer using [Discrete Flow Matching, Eq. 9](https://arxiv.org/pdf/2407.15595#page=3). [Flow Reasoning Models, §2.1](https://arxiv.org/pdf/2606.29150#page=3) give a recurrent baseline that moves from Gaussian noise to the clean endpoint. Using a shortest-route optimizer to choose targets would add task-specific supervision. Such supervision needs its own matched control, even when inference is rule-free.

## Reproduction

Run on the private archive root containing test.csv and shards/JOB_ID for the four jobs pinned in [opportunity.py](opportunity.py). The program checks the table, receipts, proposal grids, energies, and labels against their frozen hashes, rechecks canonical matches on the first eight, and independently reconstructs all eight strict flags on included panels. Output contains summary.json and opportunities.npz, with row indices and derived distances only. The six pair columns and cycle indices use the order in summary.json.

```bash
python -u opportunity.py SCORING RUN
python -m pytest -q experiments/repair_opportunity
```

Run the second command from the repository root. Tests use synthetic grids and enumerate all simple paths on small examples independently of the dynamic program.
