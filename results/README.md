# Recorded paper results

Measurements for **One Value Function for Many Permutation Puzzles**. Percentages are solve rates unless stated otherwise. The [reproduction guide](../docs/reproduction.md) links protocols to executable commands. The [bundled models](../README.md#pretrained-weights) support direct evaluation.
## Main architecture and data comparison

Development: 100 held-out move sets × 10 uniform starts, depth cap 96. The short-scramble column uses greedy solving, lengths 1–7. Rows use the original optimizer recipe unless explicitly stated.

| Model / training states | Inverses | Parameters | Short greedy | Beam 128 | Beam 512 |
|---|:---:|---:|---:|---:|---:|
| RelNet / scrambles | No | 1,060,625 | 75.1% | 11.6% | 31.9% |
| RelNet / uniform | No | 1,060,625 | 30.1% | 0.0% | 0.6% |
| RelNet / mixed | No | 1,060,625 | 72.3% | 11.1% | 26.7% |
| RelNet / scrambles | Yes | 1,060,625 | 67.9% | 32.5% | 61.8% |
| RelNet / mixed | Yes | 1,060,625 | 66.1% | 44.0% | 66.8% |
| Wider RelNet / mixed | Yes | approximately 4.12M | 61.4% | 27.1% | 56.4% |
| Transformer / mixed, seed 0 | Yes | 971,137 | 42.0% | 0.8% | 7.9% |
| Fourier composition attention / mixed | Yes | 1,036,945 | 67.1% | 14.6% | 41.6% |
| Composition with persistent pairs / mixed | Yes | 1,216,273 | 75.0% | 34.2% | 64.6% |
| MomentRelNet / mixed | Yes | 1,061,138 | 65.7% | 39.1% | 67.6% |
| SpectralRelNet / mixed | Yes | 996,753 | 75.2% | 43.3% | 70.5% |
| SpectralRelNet + relaxed distances / mixed | Yes | 997,265 | 75.0% | 46.9% | 74.8% |
| FourierNet / mixed, historical checkpoint | Yes | 1,067,617 | 75.7% | 54.8% | 79.9% |
| FourierNet + HL-Gauss + Lipschitz / mixed, seed 0 | Yes | 1,102,867 | 75.9% | 64.3% | 84.6% |
| Training-free Fourier heuristic | No | 0 | 58.5% | 1.9% | 9.5% |

Across three seeds, RelNet scores 67.2 ± 0.5% at beam 512 (66.8 / 67.7 / 67.0), the Transformer scores 8.3 ± 5.7% (7.9 / 2.9 / 14.2), and scalar FourierNet reruns score 75.6 ± 2.7% (76.3 / 77.9 / 72.6). The architecture table above preserves the seed-0 comparison; it is distinct from the three-seed means. The original 79.9% result is not that three-seed mean. The heuristic uses a different action set and is shown as a separate zero-training control.

### Scalar FourierNet rerun provenance

The historical checkpoint is `fourier_scalar` (79.9%); the three original-optimizer reruns are `fourier_scalar_seed0`, `fourier_scalar_seed1` and `fourier_scalar_seed2`. Their configurations are linked in the [README](../README.md#historical-scalar-checkpoint-versus-the-three-reruns), and their complete per-start evaluations are included in `search_results.json` with their configuration paths.

| Training seed | Beam 16 | Beam 128 | Beam 512 |
|---|---:|---:|---:|
| 0 | 4.8% | 47.8% | 76.3% |
| 1 | 8.2% | 50.7% | 77.9% |
| 2 | 3.8% | 45.0% | 72.6% |
| Mean ± sample SD | 5.6 ± 2.3% | 47.8 ± 2.9% | **75.6 ± 2.7%** |

These runs use Adam/no weight decay and hard target copies under the paired training protocol, not the historical run's sampling stream. The 79.9% checkpoint is not included in their mean. The summary command writes `scalar_reruns.json` for all three widths and includes the beam-512 aggregate as the first row of `objective_table.json` and `objectives.md`.

## Objective and curriculum

| Objective / data schedule | Beam 512, mean ± sample SD | Per-seed percentages |
|---|---:|---|
| Squared error, original optimizer | 75.6 ± 2.7 | 76.3 / 77.9 / 72.6 |
| Squared error, updated optimizer | 73.5 ± 1.1 | 72.7 / 74.8 / 73.1 |
| Squared error + Lipschitz, static mixture | **85.1 ± 0.4** | 85.5 / 84.7 / 85.0 |
| HL-Gauss, static mixture | 75.4 ± 1.7 | 76.9 / 73.6 / 75.8 |
| HL-Gauss + Lipschitz, static mixture | **84.4 ± 1.0** | 84.6 / 83.4 / 85.3 |
| Squared error, curriculum | 73.9 ± 2.1 | 76.3 / 72.8 / 72.7 |
| HL-Gauss, curriculum | 74.7 ± 0.9 | 75.3 / 73.7 / 75.1 |
| HL-Gauss + Lipschitz, curriculum | 84.0 ± 0.7 | 84.5 / 83.2 / 84.4 |

The Lipschitz penalty adds **11.5 percentage points** with squared error (paired seed/move-set bootstrap 95% interval **[8.0, 15.1]**) and **9.0 points** with HL-Gauss (**[5.3, 13.0]**). Every seed with the penalty beats every seed without it. The HL-Gauss advantage without the penalty is 1.9 points (`p=0.19`); with the penalty it is −0.6 points (`p=0.38`). The interaction is −2.5 points, interval [−6.5, 1.2]. These results attribute the reliable improvement to the edge penalty, not the histogram head or curriculum.

### Directed-action control

| Objective, original moves only | Beam 512, mean ± sample SD | Seeds 0 / 1 / 2 (%) |
|---|---:|---|
| HL-Gauss | 59.4 ± 1.0 | 60.1 / 59.8 / 58.3 |
| HL-Gauss + symmetric Lipschitz penalty | 1.3 ± 0.3 | 1.0 / 1.3 / 1.5 |

Without inverse closure, the same penalty removes **58.1 points**, interval [−65.4, −50.7]. The inverse-closed minus directed penalty effect is **67.1 points**, interval [58.2, 75.5]. The symmetric distance constraint is valid only when moves can be undone at unit cost; this is evidence for a structural constraint, not generic smoothing.

## Fresh move sets and difficulty

On 400 fresh move sets × 5 starts, beam 512 solves 82.5% with HL-Gauss + Lipschitz, 80.2% with historical scalar FourierNet, 73.1% with the matched squared-error control, 65.6% with RelNet and 6.1% with the Transformer. These are single selected checkpoints. HL-Gauss + Lipschitz improves on historical scalar FourierNet by 2.3 points (move-set bootstrap interval [0.55, 4.05]) and on matched squared error by 9.4 points ([7.15, 11.85]). The fresh comparison is distinct from the replicated development factorial.

The improved model solves 95.7%, 95.9%, 70.4% and 21.7% in fine-control groups depth 1, depth 2, depth 3 or greater, and not found within the bounded search, respectively. Group sizes are 230, 29, 106 and 35 move sets. A development-fixed rule (fine-control depth ≤2 and mean move support ≤9) selects 37% of fresh sets and solves 98.8% of their starts. This is predictive evidence, not a causal intervention on fine-control depth.

The value plateau persists. Beyond roughly 12 scramble moves, all models' mean values flatten. On shared solved paths, HL-Gauss + Lipschitz increases the average value decrease per move from about 0.50 to 0.77, without eliminating nondecreasing steps. Higher search success should not be described as recovering accurate long-range distances.

## Scaling and negative findings

With the improved objective and validation-driven stopping, shallow versus 4.21M deep FourierNet averages 84.0% versus 84.3% on development (three seeds each; difference interval −1.1 to +1.7 percentage points). On a separate fixed test bank, the comparison is 77.7% versus 78.9% (−1.1 to +3.4 points). A 7.32M deep model scores 85.1% and a 4.25M wide model 84.8%, each one seed. Four further runs were stopped after flat curves and have no final evaluation. These findings do not show a reliable scaling gain in the tested architecture and regime.

| Supplementary investigation | Headline finding |
|---|---|
| Small-puzzle representation | At n=8 with small-support moves, MLP short-greedy 86.1% (91.9% exact labels), RelNet 99.6%; broad moves make greedy play much harder |
| Looped RelNet | On the separate n=8 broad-move setting, shared recurrent passes improve greedy solving; extra test-time passes add little |
| n=9 objective screens | Squared error 87.6%, HL-Gauss 88.0%, squared error + Lipschitz 88.4%, combined 88.5%; expectile/ranking/distance variants do not clearly separate |
| Exact targets | In a separate diagnostic, FourierNet Bellman 85.0% vs exact 84.9%; exact regression plus ranking reaches 89.1% in the larger screen |
| Memorization vs generalization | Near-perfect fits to recorded exact labels do not transfer to fresh states of the same puzzle |
| Conditioning | FiLM changes 84.9% to 84.8%; full hypernetwork at n=7 trails FourierNet substantially |
| Contrastive training | 85.5% / 85.1% versus an exposure-matched 85.5% control |
| Replay | Added replay reduces the curriculum + histogram + penalty mean from 84.0% to 79.3% |
| Width without the penalty | No reliable benefit from approximately 4× the parameters |
| Continuation of scalar FourierNet | Ordinary/full-precision continuation scores 68.7%/68.1% on a separate bank where the unchanged model scores 76.6% |
| Staged solving | n=9 beam-16 84.5% versus 88.8%; wide beams close success gaps but staged paths remain longer |
| Single-cycle generator features | 74.5% without vs 74.4% with explicit cycle features |
| Per-instance fine-tuning | A single unseen puzzle drops from 62.0% to 19.5% at beam 512 despite lower training loss |
| Longer improved-objective training | Uniform-set continuation: development 83.4%, fresh 82.2%; hard-set continuation: 83.9%, 82.1%. Both solve 408/705 hard fresh starts (57.9%), versus 411/705 before continuation. No reliable gain. |
| RelNet indistinguishability | Explicit directed-generator examples have architecture-indistinguishable states at distance 2 and at least 42; the gap grows quadratically in a constructed family |
| Transfer | Pretrained RelNet helps token swapping; fine-tuning transfers negatively to cost-adapted QAP and TSP |

These rows summarize distinct protocols; they must not be pooled as if they were matched main-table runs. See the [experiment map](../docs/reproduction.md).

## Matched longer-training comparison

Both continuations resume the same 20,000-update HL-Gauss + Lipschitz checkpoint, retain optimizer and target state, and add 20,000 updates with a restarted learning-rate schedule. Hard-set sampling draws half the training move sets from those without a support-2/3 word of length ≤2; both arms still draw half their states uniformly and half from scrambles.

| Sampling over training move sets | Development W16 / W128 / W512 (%) | Fresh W512 (%) | Hard fresh starts solved |
|---|---|---:|---:|
| Original 20k checkpoint | 15.1 / 64.3 / 84.6 | 82.5 | 411/705 (58.3%) |
| Uniform, 20k further updates | 16.6 / 63.8 / 83.4 | 82.2 | 408/705 (57.9%) |
| Half hard, half easy, 20k further updates | 16.7 / 63.5 / 83.9 | 82.05 | 408/705 (57.9%) |

Hard minus uniform on the hard fresh subset is 0.0 points, interval [−1.99, 1.99]. Neither longer training nor this allocation of training examples shows a reliable benefit. These continuations were designed after the fresh difficulty analysis, so they are exploratory follow-ups rather than an independent confirmation on untouched data.

## Search cost and path quality

| Beam width | Historical scalar solved (%) | HL-Gauss + Lipschitz solved (%) | Historical mean nodes | HL-Gauss + Lipschitz mean nodes |
|---:|---:|---:|---:|---:|
| 16 | 8.3 | 15.1 | 18,485 | 17,397 |
| 64 | 39.5 | 47.8 | 52,528 | 47,755 |
| 128 | 54.8 | 64.3 | 83,529 | 71,326 |
| 256 | 70.3 | 75.5 | 123,811 | 109,395 |
| 512 | 79.9 | 84.6 | 192,672 | 165,543 |
| 1024 | 87.3 | 89.5 | 296,071 | 267,907 |

Nodes count generated successors per start, including failures. They are not wall-clock timings; hardware differed. At `n=9`, beam 256 solves 99.3% with matched squared error and 99.5% with HL-Gauss + Lipschitz; mean solved-case length/optimum is 1.0058 versus 1.0054. At beam 16 the rates are 87.6% and 88.5%, and the ratios 1.092 and 1.089. Exact distances are available for `n=9`, not `n=16`; different solved subsets prevent a general claim of better path quality.

## Machine-readable records and regeneration

- [search_results.json](search_results.json): 171 evaluation records with public model names, training seed, cohort, beam width, solved/count, per-start lengths, and generated-node counts where measured. `fresh_a` and `fresh_b` are consecutive halves of the bundled fresh cohort. Length −1 denotes failure; a null node array means the measurement did not record node counts.
- [factorial_effects.json](factorial_effects.json): paired seed/move-set intervals for the replicated objective and directed-action comparisons.
- [paired_comparisons.json](paired_comparisons.json): move-set-paired fresh and continuation comparisons.
- [value_diagnostics.json](value_diagnostics.json): paired value curves, Bellman/edge residuals and solution-path aggregates; 128 states per scramble length per move set.
- [scaling.json](scaling.json): final per-start evaluations for eight converged runs and the stopping records of four additional runs. Stopped runs have no final search measurement.
- [n9_solution_quality.json](n9_solution_quality.json) and its [summary](n9_solution_quality_comparison.json): exact distances, search lengths, solved-case ratios and comparisons on shared solves.

The architecture, curriculum, replay and width comparisons have the following per-start coverage in `search_results.json`. Each record contains 1,000 starts. For these fixed-budget models, the base name denotes seed 0; `_seed1` and `_seed2` denote the other training seeds. When present, `config` identifies the corresponding training configuration.

| Model identifier | Training seeds | Cohort | Beam widths |
|---|---|---|---|
| `relnet` | 0, 1, 2 | `development` | 16, 128, 512 |
| `transformer` | 0, 1, 2 | `development` | 16, 128, 512 |
| `curriculum_mse` | 0, 1, 2 | `development` | 16, 128, 512 |
| `curriculum_hlgauss` | 0, 1, 2 | `development` | 16, 128, 512 |
| `curriculum_hlgauss_lipschitz` | 0, 1, 2 | `development` | 16, 128, 512 |
| `replay` | 0, 1, 2 | `development` | 16, 128, 512 |
| `wide_mse` | 0, 1, 2 | `development` | 16, 128, 512 |
| `wide_hl_gauss` | 0, 1, 2 | `development` | 16, 128, 512 |
| `relnet_wide` | 0 | `development` | 16, 128, 512 |
| `scaling_wide` | 0 | `development`, `scaling_test` | 128, 512 |

The remaining development-table rows are recorded as aggregates only: the RelNet data and inverse ablations (`relnet_scrambles`, `relnet_uniform`, `relnet_mixed`, `relnet_scrambles_inverses`), the other architecture variants (`moments`, `composition`, `persistent_pairs`, `spectral`, `spectral_distances`) and the training-free heuristic.

Development arrays follow the ordered starts in `datasets/development.json.gz`: entry `10*i+j` is start `j` of move set `i`. The separate `scaling_test` arrays follow `datasets/scaling_test.json.gz`, flattening its nested `starts` in the same move-set-first order; this is the cohort called `locked` in `scaling.json`.

`scaling_wide` identifies the 4.25M-parameter HL-Gauss + Lipschitz model trained for 69,000 updates under the [validation-driven scaling protocol](../docs/reproduction.md#validation-driven-scaling). Its records carry `protocol: "validation_converged"`; their solved counts and per-start lengths match the final evaluations in `scaling.json`. The generated-node counts come from the archived evaluation outputs, since `scaling.json` does not store node counts. It is distinct from the 20,000-update `wide_mse` and `wide_hl_gauss` controls and from the fixed-budget `fourier_wide.json` architecture configuration.

```bash
uv run python -m permutation_puzzles.summarize --output outputs/results
```

This regenerates CSV search tables, the objective table and bootstrap intervals, fine-control strata, and PDF plots of the factorial and search-compute curve. Bootstrap resampling pairs training seeds and entire move sets, preserving dependence between starts belonging to the same set. The recomputed factorial intervals are checked against the recorded values.

## Compute

The paper accounts for approximately **1,683 GPU-hours**: approximately 1,651 allocated hours on the local cluster and 33 externally timed hours (rounded components). This includes training, evaluation, diagnostics and interrupted allocations. Scaling accounts for about 822 hours, the value-function intervention studies 362 hours, and the final factorial/continuation/architecture study 202 hours. These are documented allocations/timings, not a measurement of active GPU utilization. Training a FourierNet model took roughly 5–29 GPU-hours depending on hardware; this range is not a guarantee for a different GPU or software stack.
