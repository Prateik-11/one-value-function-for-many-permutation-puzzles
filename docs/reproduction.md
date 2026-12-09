# Experiment map and reproduction guide

All commands run from the repository root after `uv sync --locked`. Use a compute machine for training, analytical feature preparation, large search evaluations and exact-distance diagnostics. One visible CUDA GPU per process is sufficient. Selected pretrained models are committed under `weights/` and are available immediately after cloning. Generated outputs and full training/resume checkpoints stay in the ignored `outputs/` and `data/` directories.

## Main experiments

```bash
uv run python -m permutation_puzzles train --config configs/CONFIG.json --output outputs/CONFIG
uv run python -m permutation_puzzles evaluate --config configs/CONFIG.json \
  --weights outputs/CONFIG/model.pt --cohort development --width 512 \
  --output outputs/CONFIG/development_w512.json
```

| Paper comparison | Configuration(s) | What is controlled |
|---|---|---|
| Original architecture table | `relnet`, `transformer`, `fourier_scalar`, `moments`, `composition`, `persistent_pairs`, `spectral`, `spectral_distances` | Mixed data, inverse-closed actions, original optimizer |
| Data and inverse ablation | `relnet_scrambles`, `relnet_uniform`, `relnet_mixed`, `relnet_scrambles_inverses`, `relnet` | One RelNet architecture; state source and action closure vary |
| RelNet width | `relnet_wide` | Twice the hidden width, original recipe |
| Original-optimizer scalar reruns (Tables 1 and 2) | `fourier_scalar_seed0`, `fourier_scalar_seed1`, `fourier_scalar_seed2` | Paired, step-indexed sampling; Adam/no weight decay, hard target copies, BF16 targets; 76.3 / 77.9 / 72.6% at beam 512 |
| Objective factorial | `fourier_mse`, `fourier_mse_lipschitz`, `fourier_hl_gauss`, `fourier_hl_gauss_lipschitz` | Updated optimizer, static 50/50 data, inverse-closed actions |
| Additional seeds | Corresponding `*_seed1` and `*_seed2` files | Seeds are separate runs with separate output directories |
| Directed actions | `directed_hl_gauss`, `directed_hl_gauss_lipschitz` | Original actions for solving; reverse walks generate solvable scrambles |
| Search replay | `replay`, `replay_seed1`, `replay_seed2` | Curriculum + HL-Gauss + Lipschitz with verified search-path replay; 40/40/20 uniform/scramble/replay after update 5,000 |
| Width without the penalty | `wide_mse`, `wide_hl_gauss` and their seed variants | Doubled width under the matching curriculum, same training budget |
| Curriculum | `curriculum_mse`, `curriculum_hlgauss`, `curriculum_hlgauss_lipschitz` | Gradual scramble/uniform schedule and nonbacktracking scrambles |
| Exact small-puzzle loss screens | `n9_mse`, `n9_hl_gauss`, `n9_mse_lipschitz`, `n9_hl_gauss_lipschitz`, `n9_expectile65`, `n9_expectile70`, `n9_exact`, `n9_exact_ranking`, `n9_bootstrap_ranking`, `n9_distance_floor`, `n9_distance_features` | Same certified small-puzzle pool; 15,000 updates |

Names omit `.json`. Scientific constants shared by the objective experiments are centralized in `permutation_puzzles/settings.py`; architecture selection is in `models.py`. Configs contain the per-run settings, not just shell overrides. The published scalar reruns have explicit seed-0/1/2 configs; `fourier_scalar.json` retains the separate historical 79.9% protocol. To add further seeds, copy the config for the intended protocol and change `seed`; do not overwrite another run's output directory.

The first 100 bundled move sets are excluded from training; the subsequent 20,000 are training sets. Exact uniform sampling is conditional on a certificate that the corresponding moves generate the full symmetric group, including when inputs come from disk. Inverse closure does not change the generated group. A failed certificate aborts the run.

For the small-puzzle runs, use `--cohort n9_development --width 16`. This bundle preserves the original uniform starts and search depth cap. Exact-label training constructs a `9!` distance table per move set; this consumes several GB and can take substantial preparation time. Tables are cached in `data/labels/`.

To reproduce the greedy columns with the original fixed short-scramble and uniform cases:

```bash
uv run python -m permutation_puzzles.greedy --config configs/fourier_hl_gauss_lipschitz.json \
  --weights weights/fourier_hl_gauss_lipschitz.pt --output outputs/fourier/greedy.json
```

This uses the original-generator evaluation scrambles for all models, even when their legal actions include inverses. Evaluation caps follow the original per-puzzle diameter proxy; a beam of width one with cap 96 is a different metric.

## Matched continuation and hard move sets

First train `configs/fourier_hl_gauss_lipschitz.json` into `outputs/fourier_hl_gauss_lipschitz`, as in the README. Both continuations start from that run's final `latest.pt`, including the target network, optimizer and random-generator states:

```bash
uv run python -m permutation_puzzles train --config configs/uniform_set_continuation.json --output outputs/uniform_set_continuation
uv run python -m permutation_puzzles train --config configs/hard_set_continuation.json --output outputs/hard_set_continuation
```

Each adds 20,000 updates with a restarted warmup/cosine schedule and the continuing state-sampling stream. Uniform continuation samples training move sets uniformly. Hard continuation draws exactly half the batch's move sets from the hard subset and half from its complement. Hard means no nonidentity word of length one or two moves at most three positions; this classification is exact and uses only the training moves. Both arms retain exactly half uniform and half scrambled states. Evaluate their `model.pt` files with the main evaluator on both `development` and `fresh`. The model-only files in `weights/` do not contain optimizer state and must not be used to initialize this matched continuation.

## Exact-label and architectural diagnostics

Configurations in `configs/supplementary/` specify the separate appendix protocols. For example:

```bash
uv run python -m permutation_puzzles.supplementary --config configs/supplementary/exact_targets_n9.json --output outputs/exact_targets_n9
uv run python -m permutation_puzzles.supplementary --config configs/supplementary/film_n9.json --output outputs/film_n9
uv run python -m permutation_puzzles.supplementary --config configs/supplementary/hypernetwork_n7.json --output outputs/hypernetwork_n7
uv run python -m permutation_puzzles.supplementary --config configs/supplementary/contrastive_n9.json --output outputs/contrastive_n9
uv run python -m permutation_puzzles.supplementary --config configs/supplementary/cycle_control_n9.json --output outputs/cycle_control_n9
uv run python -m permutation_puzzles.supplementary --config configs/supplementary/cycle_features_n9.json --output outputs/cycle_features_n9
```

These exact-distance comparisons use 5,000 updates, not the 15,000-update objective screen. The `n=7` and cycle-only input pools are bundled alongside the `n=9` pool. The runner certifies full-group reachability before sampling. Each arm saves its model, exact-distance diagnostics, per-start search outcomes and training state in a separate directory. Rerunning resumes training and skips completed arms. Exact-distance tables and analytical feature caches are reconstructed on restart. Allocate enough device memory for the full table bank (48 GB or more is recommended for the full `n=9` setup).

The staged comparison first trains its 20,000-update full-puzzle classifier, then three projected-goal classifiers:

```bash
uv run python -m permutation_puzzles.supplementary --config configs/supplementary/classification_n9.json --output outputs/classification_n9
uv run python -m permutation_puzzles.supplementary --config configs/supplementary/staged_n9.json --output outputs/staged_n9
uv run python -m permutation_puzzles.supplementary --config configs/supplementary/staged_without_flags_n9.json --output outputs/staged_without_flags_n9
```

Stage flags distinguish previously solved, newly targeted and remaining pieces. The no-flags control removes these inputs. Both evaluations use the same 5,000 starts and exact optimum lengths; successful searches need not have optimal lengths. Completed stages are retained, and evaluation can be rerun from their saved weights.

## Small puzzles, memorization and per-puzzle adaptation

The same supplementary command runs the earlier small-puzzle experiments. Replace `CONFIG` with one of the names below:

```bash
uv run python -m permutation_puzzles.supplementary --config configs/supplementary/CONFIG.json --output outputs/CONFIG
```

| Configuration | Protocol |
|---|---|
| `mlp_bellman_n8`, `mlp_exact_n8` | Move-conditioned MLP, support ≤3, 30,000 updates, Bellman versus exact targets |
| `relnet_bellman_n8`, `relnet_exact_n8` | RelNet, support ≤3, 10,000 updates |
| `relnet_broad_bellman_n8`, `relnet_broad_exact_n8` | RelNet, support ≤8, 20,000 updates |
| `looped_relnet_n8` | Four shared passes; first pass has exact supervision and subsequent passes use Bellman backups |
| `memorization_lr5e-04`, `memorization_lr1e-04` | Scalar FourierNet fits a fixed exact-label bank for 10,000 updates; evaluate recorded states, fresh states of the same puzzles, and unseen puzzles |
| `instance_relnet_n16` | Adapt the original directed-action RelNet to one fixed unseen puzzle for 5,000 updates |

Small-puzzle pools, test cases and the recorded-label bank are bundled. The `n=8` runner computes exact tables, applies the original diameter filter, and preserves the original short-scramble/uniform evaluation cases. These are different from the `n=16` development benchmark. All training move sets are certified before uniform sampling. The memorization bank includes parent states and their successors, so best-step accuracy on fitted examples is distinguishable from generalization to fresh states.

Before the per-puzzle adaptation command, train `configs/relnet_scrambles.json` into `outputs/relnet_scrambles`. The adaptation uses half short scrambles and half states from persistent random walks; the latter are reachable walk states, not described as uniform samples. Recovery includes the walker pool and generator state. The original untouched pretrained model is also evaluated on the same starts.

## Value-plateau diagnostics

```bash
uv run python -m permutation_puzzles.value_diagnostics --output outputs/value_diagnostics
```

This evaluates the three bundled FourierNet checkpoints on identical nonbacktracking scrambles and uniform states, saves results after each move set, and reports predicted values, Bellman residuals, successor margins and edge violations. Settings are centralized in `configs/value_diagnostics.json`. The paired comparison uses **128 scrambles per length per move set** on 100 development move sets (12,800 states per point), as recorded in the diagnostic runs. The archived numerical curves and solution-path aggregates are in `results/value_diagnostics.json`; the summary command regenerates the curve plot. A flat Bellman residual is not evidence of accurate long-range distances.

## Validation-driven scaling

Use the dedicated runner for the paper's converged scaling comparison:

```bash
uv run python -m permutation_puzzles.scaling --model shallow --seed 0
uv run python -m permutation_puzzles.scaling --model depth2 --seed 0
uv run python -m permutation_puzzles.scaling --model depth4 --seed 0
uv run python -m permutation_puzzles.scaling --model wide --seed 0
```

Run independent model/seed combinations on separate GPUs if available. Settings are in `permutation_puzzles/scaling/config.py`. The bundled validation bank has 20 new move sets; a separate test bank has 100. These are distinct from the 100 development sets and 400 fresh sets used elsewhere in the paper. The runner verifies disjointness, builds fixed training/validation probes, logs total and excess losses, and writes `curves.pdf` with a logarithmic y axis.

There is no fixed stopping horizon. Learning rate starts at `5e-4` after warmup and reduces by a factor of five after eight non-improving validation observations, down to `5e-6`. Stopping requires at least 30,000 updates, 20 observations at the final learning rate, a relative-improvement interval within ±1% for both losses, a smoothed range below 3%, target drift below 0.5%, and two consecutive confirmations. Both final and best-validation checkpoints are evaluated. Allocation expiry is a restart, not a convergence decision.

Outputs live under `data/scaling/runs/` and summaries under `outputs/scaling/`. Rerun the same command after interruption. The ordinary `depth_0`, `depth_2`, `depth_4` and `fourier_wide` JSON configs expose checkpoint-compatible architectures at a fixed 20,000-update budget; **those configs alone do not reproduce the converged scaling protocol**.

## Training-free heuristic and structural diagnostic

```bash
uv run python -m permutation_puzzles.heuristic --cohort development --width 512 \
  --output outputs/heuristic/development_w512.json
uv run python -m permutation_puzzles fine-control --cohort fresh --output outputs/fine_control.json
uv run python -m permutation_puzzles.indistinguishability --n 24
```

The heuristic uses original directed actions, matching its paper row. Fine-control computation uses inverse closure, bounded breadth-first search and explicit censoring; missing depths must not be treated as exact distances. The original fresh-cohort feature records are included. The constructive diagnostic does not use benchmark states or fitted weights.

## Transfer experiments

The pretrained RelNet is bundled at `weights/relnet.pt`. The generator creates exact task labels; TSP also requires a C++ compiler. For each of `tokens`, `qap` and `tsp`:

```bash
uv run python -m permutation_puzzles.transfer_data tokens
uv run python -m permutation_puzzles.transfer tokens --seed 0
```

Repeat with seeds 1 and 2. Each call covers the small/large data budgets and scratch, fine-tuned, randomly frozen, and pretrained-frozen backbones. `--arm` selects one variant. `--smoke` uses a small validation run and must be used consistently for data generation and training. Settings and task sizes are centralized in `transfer_config.py`. Data and resume checkpoints are in `data/transfer/`; summaries are in `outputs/transfer/`. Frozen controls distinguish a pretraining benefit from a useful randomly initialized representation.

## Exporting trained models

The README evaluation commands use the bundled checkpoints directly. To extract a model-only file from a trusted training checkpoint:

```bash
uv run python -m permutation_puzzles export-weights \
  --checkpoint /path/to/trusted/checkpoint.pt \
  --config configs/fourier_hl_gauss_lipschitz.json \
  --output weights/fourier_hl_gauss_lipschitz.pt
```

This accepts the original `model`, `net`, `state_dict`, or raw tensor mapping, verifies strict compatibility with the selected architecture, and writes only model tensors plus the public config. Use this format for sharing model files; optimizer state, RNG state, absolute paths, and private run metadata are excluded. The export command uses unrestricted loading for trusted historical checkpoints; normal evaluation uses PyTorch's restricted weights-only loading. Full resume checkpoints remain local.

## Interruption and storage

The main runner checkpoints model, target, optimizer, random generators, history and completed update count. The sampler uses a step-indexed stream. Signals request a save at an update boundary; exit status 75 asks an external scheduler to relaunch. For Slurm, enable your site's requeue policy and signal sufficiently before the time limit. A hard kill can lose work since the most recent periodic checkpoint. Evaluation resumes at completed case batches.

A run directory is bound to its config, software, source hashes and data. Changed settings require a new output directory. Ordinary training retains a final model and latest resume state; scaling additionally retains the matched-budget and best-validation selections. Cache/label files can be regenerated. Only the selected model exports under `weights/` are tracked; generated caches, labels and full training checkpoints remain ignored.

## Environment and comparison protocol

Historical architecture runs and later experiments used different PyTorch/CUDA builds and hardware. The lockfile uses PyTorch 2.7.1/CUDA 12.8; some historical runs used PyTorch 2.5.1. Search is sensitive to small changes in close rankings. Seeds fix the intended random streams but do not promise bitwise equality across hardware/software. Validate evaluation with the bundled checkpoints, then retrain using the corresponding configuration. The historical 79.9% checkpoint uses `fourier_scalar.json`. The 75.6 ± 2.7% replicated comparison uses `fourier_scalar_seed0.json`, `fourier_scalar_seed1.json` and `fourier_scalar_seed2.json`. Those runs retain the original optimizer while using the paired runner's indexed sampler and microbatch accumulation. See the [training and evaluation commands](../README.md#historical-scalar-checkpoint-versus-the-three-reruns).

Main objective comparisons keep the updated optimizer and state stream fixed. The fresh cohort is different from the development and scaling-test banks. Appendix studies use their own puzzle sizes, pools, training budgets and metrics; their results must not be pooled into a single matched comparison.
