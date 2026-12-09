# One Value Function for Many Permutation Puzzles

Reference implementation of **One Value Function for Many Permutation Puzzles** by Alex Kozik and Prateik Sinha.

https://github.com/user-attachments/assets/34292fbf-5e4a-458f-b022-2bb49b26f47d

We learn one cost-to-go function conditioned on both a permutation state and its allowed moves, then use it to guide beam search on unseen move sets. FourierNet supplies the network with single-piece and pair random-walk statistics. For inverse-closed actions, a sampled edge-Lipschitz penalty improves search guidance with either squared-error or HL-Gauss regression. The full factorial attributes the gain to the penalty; changing the value head alone gives no reliable improvement.

The repository includes the implementation, fixed benchmark inputs, pretrained models, and per-start results. [Method](docs/method.md) explains the architecture and objectives; [reproduction](docs/reproduction.md) maps experiments to commands; [results](results/README.md) documents the measurements and scientific conclusions.

## Main results

Uniform starts on 100 held-out development move sets, beam width 512. Mean ± sample standard deviation over three training seeds:

| Model / objective | Solve rate (%) |
|---|---:|
| RelNet | 67.2 ± 0.5 |
| Modern Transformer | 8.3 ± 5.7 |
| FourierNet, squared error, original-optimizer reruns | 75.6 ± 2.7 |
| FourierNet, squared error, updated optimizer | 73.5 ± 1.1 |
| FourierNet, HL-Gauss | 75.4 ± 1.7 |
| FourierNet, squared error + Lipschitz | **85.1 ± 0.4** |
| FourierNet, HL-Gauss + Lipschitz | **84.4 ± 1.0** |

RelNet and Transformer use the original optimizer. The scalar FourierNet reruns retain that optimizer in the paired training protocol below; the other four FourierNet objective rows use the updated optimizer and static 50/50 mixture.

The HL-Gauss + Lipschitz checkpoint analysed in the paper solves **82.5% of 2,000 uniform starts on 400 fresh move sets**, compared with 80.2% for the historical scalar FourierNet and 73.1% for the matched squared-error control. On directed actions the symmetric penalty is invalid and reduces the three-seed mean from **59.4% to 1.3%**. Depth/width scaling and longer training do not yield a reliable gain in the tested setting. The value plateau persists despite better search guidance.

## Install

Use Python 3.11 and [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
uv sync --locked
uv run python -m permutation_puzzles --help
```

The lockfile pins PyTorch 2.7.1 with CUDA 12.8 on Linux and the standard PyTorch 2.7.1 build on Apple Silicon macOS; Windows is not supported. Training requires a CUDA-capable NVIDIA GPU; use a driver compatible with this build. The reported experiments used several GPU types, typically with 48–96 GB VRAM. Memory used by the analytical feature cache is bounded by available device memory. Smaller GPUs may require reducing `microbatch` (paired and stable recipes) or `value_chunk` in a copied config; record such changes when comparing results. The original recipe uses the full batch for its online update. CPU evaluation is supported with `--device cpu` but is slow for the full benchmark.

Training inputs and fixed evaluation cases are included as compact JSON archives (under 6 MB compressed). Certify their reachability once:

```bash
uv run python -m permutation_puzzles prepare --n 16
```

This checks that each move set generates the full symmetric group. Certificates are bound to input SHA-256 hashes and cached under `data/`. Uniform sampling from a proper subgroup is rejected. `data/` and `outputs/` are ignored by Git; on a shared cluster, point `data/` at your own scratch volume before running. Published models in `weights/` are tracked in Git.

## Pretrained weights

The ten pretrained models are included in [weights/](weights/) as ordinary Git files, totaling **42.8 MB**. Cloning or downloading this repository includes them; no separate download or Git LFS setup is required.

| Model | Checkpoint | Config |
|---|---|---|
| FourierNet + HL-Gauss + Lipschitz, seed 0 | [fourier_hl_gauss_lipschitz.pt](weights/fourier_hl_gauss_lipschitz.pt) | [Config](configs/fourier_hl_gauss_lipschitz.json) |
| FourierNet + HL-Gauss + Lipschitz, seed 1 | [fourier_hl_gauss_lipschitz_seed1.pt](weights/fourier_hl_gauss_lipschitz_seed1.pt) | [Config](configs/fourier_hl_gauss_lipschitz_seed1.json) |
| FourierNet + HL-Gauss + Lipschitz, seed 2 | [fourier_hl_gauss_lipschitz_seed2.pt](weights/fourier_hl_gauss_lipschitz_seed2.pt) | [Config](configs/fourier_hl_gauss_lipschitz_seed2.json) |
| FourierNet, squared-error matched control | [fourier_mse.pt](weights/fourier_mse.pt) | [Config](configs/fourier_mse.json) |
| FourierNet + squared error + Lipschitz, seed 0 | [fourier_mse_lipschitz.pt](weights/fourier_mse_lipschitz.pt) | [Config](configs/fourier_mse_lipschitz.json) |
| FourierNet + squared error + Lipschitz, seed 1 | [fourier_mse_lipschitz_seed1.pt](weights/fourier_mse_lipschitz_seed1.pt) | [Config](configs/fourier_mse_lipschitz_seed1.json) |
| FourierNet + squared error + Lipschitz, seed 2 | [fourier_mse_lipschitz_seed2.pt](weights/fourier_mse_lipschitz_seed2.pt) | [Config](configs/fourier_mse_lipschitz_seed2.json) |
| FourierNet, scalar head (historical) | [fourier_scalar.pt](weights/fourier_scalar.pt) | [Config](configs/fourier_scalar.json) |
| RelNet, mixed states + inverses | [relnet.pt](weights/relnet.pt) | [Config](configs/relnet.json) |
| Transformer | [transformer.pt](weights/transformer.pt) | [Config](configs/transformer.json) |

Each file contains model tensors and its public experiment config. [manifest.json](weights/manifest.json) records parameter counts, file sizes, config paths and SHA-256 hashes. Verify the bundled files with:

```bash
(cd weights && sha256sum --check SHA256SUMS)
```

Evaluation also accepts a raw PyTorch `state_dict`. See [model export](docs/reproduction.md#exporting-trained-models) for extracting model-only files from training checkpoints. Optimizer and resume checkpoints belong under the ignored `outputs/` or `data/` directories.

## Evaluate a pretrained model

The development cohort contains 100 held-out move sets × 10 uniform starts. The fresh cohort contains 400 different sets × 5 starts. The depth cap is 96 in both cases.

```bash
uv run python -m permutation_puzzles evaluate \
  --config configs/fourier_hl_gauss_lipschitz.json \
  --weights weights/fourier_hl_gauss_lipschitz.pt \
  --cohort development --width 512 \
  --output outputs/fourier/development_w512.json

uv run python -m permutation_puzzles evaluate \
  --config configs/fourier_hl_gauss_lipschitz.json \
  --weights weights/fourier_hl_gauss_lipschitz.pt \
  --cohort fresh --width 512 \
  --output outputs/fourier/fresh_w512.json
```

Reference seed-0 results: **846/1,000** development starts and **1,650/2,000** fresh starts solved. Search saves completed batches; rerunning the same command resumes it. Output JSON includes solved counts, per-start path lengths (`-1` means failure), and generated successor counts. Checkpoint and cohort hashes prevent mixing incompatible partial results. Small numerical differences across GPU/PyTorch versions can change search rankings.

For RelNet, use `configs/relnet.json` and `weights/relnet.pt`; for the Transformer use `configs/transformer.json`; for the historical scalar FourierNet checkpoint use `configs/fourier_scalar.json`. Always pair weights with their architecture's config.

To reproduce the search-compute curve, evaluate both FourierNet checkpoints at widths **16, 64, 128, 256, 512, 1024**, with a separate output filename for each width.

## Train from scratch

```bash
uv run python -m permutation_puzzles train \
  --config configs/fourier_hl_gauss_lipschitz.json \
  --output outputs/fourier_hl_gauss_lipschitz
```

The config specifies 20,000 updates, batch size 4,096, exactly half uniform and half scrambled states, inverse-closed actions, AdamW, warmup/cosine learning rate, EMA targets, and the paper's histogram/Lipschitz objective. The `*_seed1.json` and `*_seed2.json` files reproduce the additional seeds.

`model.pt` is the final model; `latest.pt` is the resumable state. Rerun the **same command** to resume. SIGINT, SIGTERM and SIGUSR1 request a save at a safe update boundary and exit with code 75. A scheduler must relaunch that command; the program does not depend on Slurm. Only the latest resume checkpoint and final model are retained. Reusing an output directory after changing its config, code or software version is rejected.

The architecture/data experiments use `recipe: original`: Adam with hard target copies and the original state stream. The scalar reruns use `recipe: paired`: the original optimizer with a step-indexed sampling stream and microbatch accumulation. The updated objective experiments use `recipe: stable`: AdamW/EMA and FP32 targets with that same indexed stream. See the [experiment map](docs/reproduction.md) for all configurations.

## Historical scalar checkpoint versus the three reruns

`configs/fourier_scalar.json` specifies the **historical training protocol** and evaluates the bundled `weights/fourier_scalar.pt` checkpoint that solved **79.9%** at beam 512. It is **not** the config for the 76.3% rerun. The replicated rows in Tables 1 and 2 use these separate configurations:

| Run | Configuration | Development beam-512 solve rate |
|---|---|---:|
| Rerun, seed 0 | [fourier_scalar_seed0.json](configs/fourier_scalar_seed0.json) | 76.3% |
| Rerun, seed 1 | [fourier_scalar_seed1.json](configs/fourier_scalar_seed1.json) | 77.9% |
| Rerun, seed 2 | [fourier_scalar_seed2.json](configs/fourier_scalar_seed2.json) | 72.6% |
| Mean ± sample SD | These three reruns only | **75.6 ± 2.7%** |

The reruns use the same scalar architecture, Adam at `5e-4` with no weight decay, hard target copies every 100 updates, and BF16 target inference. They use the paired runner's step-indexed 50/50 state stream and 512-state microbatches, rather than the historical runner's persistent sampling stream and full-batch update. The historical checkpoint is excluded from this three-seed mean.

```bash
for seed in 0 1 2; do
  uv run python -m permutation_puzzles train \
    --config configs/fourier_scalar_seed${seed}.json \
    --output outputs/fourier_scalar_seed${seed}
  uv run python -m permutation_puzzles evaluate \
    --config configs/fourier_scalar_seed${seed}.json \
    --weights outputs/fourier_scalar_seed${seed}/model.pt \
    --cohort development --width 512 \
    --output outputs/fourier_scalar_seed${seed}/development_w512.json
done
```

The per-start rerun records are included at widths 16, 128 and 512 under `fourier_scalar_seed0`, `fourier_scalar_seed1` and `fourier_scalar_seed2` in `results/search_results.json`. The `fourier_scalar` records refer only to the historical checkpoint. `python -m permutation_puzzles.summarize --output outputs/results` regenerates the rerun means and sample SDs alongside the objective table. Exact numerical agreement across hardware/software is not guaranteed.

## Quick validation

On a compute machine:

```bash
uv run pytest -q
uv run python -m permutation_puzzles train --config configs/smoke.json --output outputs/smoke
```

Tests check move orientation, subgroup rejection, goal anchoring, model sizes, histogram normalization, the training-free features and the explicit indistinguishability certificate. CUDA tests also cover interrupted/resumed training, the original training recipe, resumable evaluation, and a scaling optimizer/validation step. The smoke config uses two training sets, eight states per update, and two updates; its outputs are not paper results.

## More experiments and documentation

- [Architecture and objective](docs/method.md): input/output conventions, Fourier features, model variants and loss definitions.
- [Experiment map and reproduction commands](docs/reproduction.md): paper sections, configurations, supplemental analyses and environment differences.
- [Recorded results](results/README.md): reported measurements, full per-start search outcomes and interpretation limits.
- `python -m permutation_puzzles fine-control --cohort fresh --output outputs/fine_control.json` recomputes the bounded difficulty diagnostic on CPU. This can take substantial time; records are saved after each move set. Precomputed features are included in `datasets/fresh_features.json`.
- [CITATION.cff](CITATION.cff) contains the paper title and author metadata.

## License

The code, configurations, datasets and pretrained weights in this repository are released under the [MIT License](LICENSE).
