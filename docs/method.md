# Task, architectures, and objectives

## Problem and conventions

A puzzle is a permutation state and a move set. The same model receives many different puzzles; moves are inputs, not a fixed action vocabulary. At position `p`, `state[p]` is the piece currently there. A move `g` acts by `next_state = state[g]`. The goal is `state[p] == p` for every position. Every move costs one; the learned scalar estimates remaining moves. Search explicitly anchors the goal at zero.

For example, `state=[2,0,1,3]` and `g=[1,2,0,3]` give `[0,1,2,3]`. A batch has state shape `(B,n)`, permutations `(B,M,n)`, and a Boolean mask `(B,M)` identifying real actions. Padded identity moves are excluded from the minimization and search.

The main benchmark uses `n=16`, 20,000 training move sets, 100 development sets, and a separate fresh cohort of 400 sets. Sets contain 2–10 original moves. Adding inverses deduplicates the union and can increase the action count to 20. For the main inverse-closed recipe, the expanded actions are used for both scrambles and search. Uniform states come from an exact uniform permutation sampler after a group-generation certificate proves that the move set generates all of the symmetric group. A long random walk is not used as a uniform sampler.

## Why composition information?

A useful value must reflect which combinations of moves can return pieces home. A misplaced-piece count and a model seeing only individual move edges have limited access to this information. FourierNet precomputes random-walk operators in small permutation representations, then learns a readout of their action on the current state. It never enumerates the full `16!` state graph.

## FourierNet

For original or inverse-closed actions `G`, use row permutation matrices

```text
R(g)[i,j] = 1 if j == g[i], else 0
A1 = mean over g in G of R(g)
A2 = mean over g in G of (R(g) tensor_product R(g))
```

The pair operator averages the joint action of the **same move** on both pieces. It is not `A1 tensor_product A1`, which would move the two pieces independently. The implementation also builds sign-weighted operators, weighting each generator by its permutation parity.

For powers `{1,2,3,4,6,8,12,16}`, features query single-piece and ordered-pair return/reachability probabilities, signed counterparts, support, and cross-position relationships. There are 41 features per position, 106 per ordered pair, and 12 global features in the main model. Shared MLPs embed pair features at width 176, pool pairs into position features of width 352, and pool positions into a scalar or histogram readout. This is set pooling, not a sequence model; relabeling positions/pieces consistently and reordering moves do not change the intended function.

```text
state + masked moves
    -> fixed single-piece/pair operator powers
    -> state-conditioned per-position, per-pair, global features
    -> shared pair MLP -> pair pooling
    -> shared position MLP -> position pooling
    -> value readout (scalar or 51 logits)
```

The scalar network has **1,067,617** learned parameters; the 51-bin version has **1,102,867**. Main FourierNet has **no exact-distance inputs**. Operator caches contain analytical features, not learned embeddings or training labels. Cache construction uses FP32 operators and deterministic block shapes; the same features can be recomputed when a cache entry is evicted.

Implementation: [`operator_features.py`](../permutation_puzzles/operator_features.py), [`fourier.py`](../permutation_puzzles/fourier.py), [`objectives.py`](../permutation_puzzles/objectives.py).

## Value iteration and the objective

With target network `V_target`, the regression target is

```text
y(s) = 0                                         if s is solved
       1 + min_g max(0, V_target(s[g], G))         otherwise
```

The scalar control minimizes mean squared error. HL-Gauss converts this scalar target to a smoothed categorical target: integrate a Gaussian centered on the clipped target over **51 equal-width bins spanning [0,50]**, renormalize the masses, and minimize cross entropy. Gaussian standard deviation is 0.75 bin widths. The predicted value is the probability-weighted mean of the bin centers. The target represents a smoothed regression label, not an empirical distribution of solution lengths.

For inverse-closed actions, true shortest-path distances obey `|d(s)-d(s[g])| <= 1`. One uniformly chosen real action per training state supplies the penalty

```text
0.5 * mean(relu(abs(V(s) - V(s[g])) - 1) ** 2)
```

Both endpoint predictions receive gradients. Goal anchoring also applies to this penalty. This is a sampled local soft penalty, not a global Lipschitz guarantee and not spectral normalization. With directed actions the symmetric bound need not hold. The directed ablation reduces HL-Gauss solving from 59.4% to 1.3% when this penalty is added. With inverse closure, the penalty instead adds 11.5 percentage points for squared error and 9.0 for HL-Gauss. The factorial gives no reliable advantage to the histogram head alone.

The updated recipe uses AdamW, weight decay `1e-4`, 500-step warmup, cosine decay from `5e-4` to `1e-5`, gradient clipping at norm 1, EMA targets at rate `0.01`, and full-precision target evaluation. Online TF32 matrix multiplication may be enabled. The original architecture recipe uses Adam at `5e-4`, hard target copies every 100 updates, and BF16 autocast for target evaluation. The original-optimizer scalar reruns keep Adam and hard target copies but use the paired runner's step-indexed sampler and 512-state microbatches. They are distinct from the historical 79.9% training stream. These differences are exposed as separate recipes; the objective factorial holds the updated recipe fixed.

Implementation: [`update.py`](../permutation_puzzles/update.py), [`sampling.py`](../permutation_puzzles/sampling.py), [`settings.py`](../permutation_puzzles/settings.py), [`value_iteration.py`](../permutation_puzzles/value_iteration.py).

## Baselines and architectural variants

| Model | Design | Parameters |
|---|---|---:|
| RelNet | Four relation-aware attention layers, width 128, four heads, pair width 32; fixed-point, cycle and move-edge features | 1,060,625 |
| Transformer | Four bidirectional blocks, width 128, four heads, pre-RMSNorm, Q/K normalization, SwiGLU width 384 and RoPE | 971,137 |
| MomentRelNet | RelNet augmented with walk moments | 1,061,138 |
| Fourier composition attention | Composition-aware position and move tokens | 1,036,945 |
| Composition with persistent pairs | Carries pair states across attention layers | 1,216,273 |
| SpectralRelNet | Analytical operator features followed by relation-aware attention | 996,753 |
| SpectralRelNet + relaxed distances | Adds exact one-/two-piece graph distances | 997,265 |

The Transformer embeds each state piece ID at rotary position `p`. A move token embeds the flattened `n x n` permutation matrix with a `256 -> 256 -> 128` MLP at `n=16`. Move tokens and the value token use rotary position zero; token-type embeddings distinguish their roles. It is a competitive modern block design, but this experiment does not establish that a larger or better-tuned Transformer cannot solve the task.

The training-free Fourier heuristic is a separate control. It uses variance-normalized return traces in three low-order irreducible representations, powers 1–40, and a fixed Gaussian matched filter. It uses the **original directed moves** and zero learned parameters; it is neither FourierNet nor an admissible distance bound.

## Scaling, limitations, and mathematical diagnostic

Depth scaling inserts identity-initialized residual MLP blocks into the pair, position, token and output MLPs. Two blocks give 4,213,139 parameters, four give 7,323,411; this deepens the readout without increasing the operator powers or adding message-passing rounds. The scaling runner changes learning rate using fixed, separate validation puzzles and requires a sustained flat window before stopping. Its total and excess-loss plots use logarithmic y axes.

HL-Gauss + Lipschitz lifts far-state predictions but does not remove the plateau: predictions still flatten beyond approximately 12 scramble moves. A lower regression residual does not guarantee improved successor ordering. Fine-control depth (the shortest discovered word moving two or three positions) predicts difficulty; a censored search does not prove that such a word is absent.

`python -m permutation_puzzles.indistinguishability --n 24` constructs an explicit RelNet ambiguity with a near state at distance 2 and a far-state lower-bound certificate. The generators are directed. The proof relies on identical pair-feature row multisets, preserved by RelNet's pooling. This is a worst-case architecture limitation, not an estimate of its frequency in the random benchmark.

## Intellectual sources and modifications

The multi-puzzle value function follows the general idea of conditioning a value function on task information (Schaul et al., *Universal Value Function Approximators*, 2015). Approximate value iteration followed by search is related to Agostinelli et al., *Solving the Rubik's Cube with Deep Reinforcement Learning and Search*, 2019. HL-Gauss follows Farebrother et al., *Stop Regressing: Training Value Functions via Classification for Scalable Deep RL*, 2024, building on histogram regression losses (Imani and White, 2018). These references are also in [references.bib](references.bib).

The puzzle-conditioned RelNet and FourierNet implementations here are project architectures, not unchanged copies of a standard off-the-shelf network. FourierNet's fixed representations use classical permutation/representation theory; the choice of state-conditioned operator features and learned set readout is the project-specific architecture. The added histogram head, sampled edge penalty, modernized optimizer recipe, residual depth variants and Transformer comparison are explicitly separated in configs.
