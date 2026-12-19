# Making two alternatives part of energy descent

[Reader notebook](../../docs/parallel_hypotheses/notebook.pdf) · [Scientific review](REVIEW.md) · [Decision before training](LOCK.md) · [Solver](descent.py)

The goal is to improve the number of whole mazes solved at a fixed budget. An ordinary energy reasoner already revises guesses and can restart. We want it to learn which positions to reconsider together and which parts of the resulting trajectories to keep. The proposed system modifies both the latent dynamics and how we train the solver. A single block uses no knowledge of the route alphabet or legal moves.

## What a step means

The upstream [scalar energy and step](https://github.com/wwillchen/ebr/blob/5036bda850a3db12f0db381935d1a4cbbfda9c30/models/energy.py#L190-L245) act on 900 hidden vectors of dimension 256. The input embedding is $x$. Let $N$ normalize each vector to unit RMS and $S$ normalize a whole board to unit RMS. With fresh noise $\epsilon$ and a learned scalar $E_\theta$,

$$v=N(z)+0.4\epsilon,\qquad z' = S(v-250\nabla_v E_\theta(v,x)).$$

The energy sees $v+x$ followed by two attention blocks and a summed scalar head. A separate linear decoder $Wz$ supplies StableMax output probabilities. The official solver selects the final candidate of lowest energy evaluated on $N(z)$ with the real input. A complete answer is always the decoder output. We do not assemble a path after decoding.

## What changes during one round

1. **Choose positions.** At position $i$, project $[N(z_i),N(x_i),p_i]$ to 64 features $f_i$. A preliminary priority is a learned scalar minus the top-two log probability gap clipped at six. Use the softmax-weighted board summary to form a query. Its dot product with $f_i$ plus that priority gives $s_i$. The smooth intervention strength is $a_i=1-\exp(-48\,\mathrm{softmax}(s)_i)$. Its sum is at most 48. This is a soft budget on how far to intervene. All three copies still compute every position. The continuous choice receives downstream gradient. The discrete identities of the two answers and the gap are stop-gradient choices.

2. **Pose an alternative.** Write $r=N(z_i)$ and $u$ for the unit difference between the two leading decoder weight rows. Use a learned unit vector $h$ and a learned margin $m \in [2,8]$. The two targets before interpolation are

$$r_\pm=(I-uu^\top)r\ \pm\ m\left[u+\tfrac12(I-uu^\top)h\right].$$

   Interpolate $r$ toward each target by $a_i$, restore the original token scale and cast to BF16. At full strength the signed projection is exactly $\pm m$ before rounding. At partial strength the second copy can keep its old favorite. Even a reversed pair need not beat a third token. There is no guarantee of mutually consistent guesses across a board.

3. **Give the hypothesis one step.** For a proposed state $b$, put $d=N(b)-N(z)$ and use $x-2d$ for the first descent. This changes the energy gradient at the proposal. Restore $x$ for the second descent. The neutral copy starts at $z$ with $d=0$. All copies at a given step use identical additive noise. Capture the transient and released states. The first implementation only changed the initial state. Its small changes largely disappeared. The transient is now also an input to the reader.

4. **Read the effects.** For each lane $k$ use its normalized released state $r_k$, deviation from the neutral $n$, temporary change relative to neutral, deviation from the lane mean, output probabilities and their change, RMS size of the released change and $a_i$. A shared encoder maps them to $c_k$. A softmax over three learned votes gives $g_k$. Form $t=\sum_k g_k(c_k-c_0)$ and

$$w=\sigma(A t+b)(I-\hat n\hat n^\top)\left[\sum_k g_k(r_k-n)+Bt\right].$$

   Here $\hat n$ has Euclidean norm one. Normalize $n+w$ to unit RMS and restore the neutral token scale. The projection avoids spending an update on pure rescaling which the next step erases. When all lanes are identical the differences vanish. A copied neutral record reproduced a neutral-only replay exactly in the GPU audit.

5. **Repeat and settle.** A second round takes the written state as its input, with shared parameters. The positions can move. Three ordinary descent steps follow. The final state is the sole input to the next pass. Neither alternate can win by answering early. Every new proposal depends on the state at that point. A weak write, ignored lane or repeated proposal remains possible.

## Comparable programs

| Solver | Parameters | Per-pass depth | Descent work | Graded work in training |
|---|---:|---:|---:|---:|
| Unchanged released EMA | 1,773,064 | 42 | 42 | — |
| Continued serial | 1,773,064 | 42 | 42 | 15 |
| Learned free direction | 1,910,476 | 34 | 42 | 15 |
| Opposing answers | 1,910,476 | 34 | 42 | 15 |

The free-direction solver uses $(I-hh^\top)r\pm mh$ instead. It can learn an answer-related direction from its features and has the same number of weights. The two solvers share the temperature, noise, selector, read and write networks, and learning objective. The exact perturbation magnitudes need not match because the answer-conditioned model also has an orthogonal term. Improvements would support the package as built. A sharper attribution would require matching magnitudes or removing the orthogonal term.

The full pass costs $27+2\times3\times2+3=42$ descents. The serial solver has eight more steps of sequential depth per pass. The three lanes are one stacked batch. Five independent starts of eight passes each spend 1,680 descents and five endpoint energy measurements per puzzle. Ignore none of the overhead in timing. Only the count of core updates is matched. Wall time can differ. One unchanged baseline is the released EMA using the same fused math and draws as our other models. This is a fresh matched evaluation of released weights. The authors' published draws and exact numerics can differ.

## What gets trained

The whole solver is trainable. This paragraph describes the initial protocol. The [corrected version](RECOVERY.md) restores the original orientation before every graded step. For each training episode renew the batch from a uniform subset of 24 out of 8,000 oriented training examples. Each original supplied the same eight dihedral transforms. The episode length is drawn uniformly from $(1,1,2,2,3)$. Use 27 prefix steps on repeats. On a fresh batch use 27 with probability 0.2 and otherwise a uniform 5 through 27. The prefix has no gradient. Detach the state across segments. Within a segment both rounds and the final recovery are fully connected via [the energy level](https://github.com/wwillchen/ebr/blob/5036bda850a3db12f0db381935d1a4cbbfda9c30/models/energy.py#L285-L319). The stock rollout [returns a detached state](https://github.com/wwillchen/ebr/blob/5036bda850a3db12f0db381935d1a4cbbfda9c30/models/energy.py#L622-L636).

The objective is endpoint StableMax cross-entropy over 900 cells plus 0.5 times the ramp-weighted intermediate losses (weights 1,2,3,4 divided by 10), 0.02 times convergence BCE for the exact target at the end, and 0.2 times a local gate loss. Intermediate predictions are the two updated states and the first two recovery steps. The serial arm is graded at the same work counts. For each released lane the detached log probability of the target forms a teacher by a softmax across lanes at temperature 0.5. Weight its KL divergence to the vote by the spread in log probability capped at one, then average over rounds and positions. The serial model has no gate. Neither lane is trained to copy the entire reference on its own. Targets are supplied only after a forward segment and never enter the next state.

All arms use fresh AdamW states, weight decay 0.01, betas 0.9 and 0.95, unit global gradient clipping, 300 warmup steps and cosine decay to 15% of peak. Peak rates are $10^{-5}$ for the backbone and $6\times10^{-4}$ for new parameters. EMA decay 0.995. The paired models see the same training indices, resets and draw seeds. We run the attention derivative self-test under a forked random state before starting. The [training code](fit.py) hashes the complete curriculum. Checkpoints contain recoverable EMA parameters and provenance. They do not contain a resumable optimizer.

This continuation deliberately changes the data presentation, objective and optimizer relative to [official training](https://github.com/wwillchen/ebr/blob/5036bda850a3db12f0db381935d1a4cbbfda9c30/config/train/maze_hard.yaml). The continued serial arm tests those shared choices. Retain the untouched release as a co-primary comparator.
