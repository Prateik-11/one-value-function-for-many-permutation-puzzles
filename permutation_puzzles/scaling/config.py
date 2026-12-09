"""Scientific settings for this study. Freeze before submitting training jobs."""

from pathlib import Path

from permutation_puzzles.io import ROOT

DATA = ROOT / "data" / "scaling"
REPORT = ROOT / "outputs" / "scaling"
SEEDS = (0, 1, 2)
ARMS = {
    "shallow": dict(scale=1, blocks=0),
    "depth2": dict(scale=1, blocks=2),
    "depth4": dict(scale=1, blocks=4),
    "wide": dict(scale=2, blocks=0),
}
# All model sizes use the same objective, sampling, features, batch and target updates.
RECIPE = dict(
    loss="hlgauss",
    stable_targets=True,
    tau=0.65,
    lipschitz=0.5,
    rank="none",
    rank_weight=0.1,
    floor=False,
    distances=False,
    curriculum="none",
    nonbacktracking=False,
    replay=False,
    scale=1,
    directed=False,
    uniform_fraction=0.5,
)
SETTINGS = dict(
    batch=4096,
    microbatch=512,
    value_chunk=2048,
    lr=5e-4,
    warmup=500,
    weight_decay=1e-4,
    grad_clip=1.0,
    ema=0.01,
    log_every=100,
    save_every=100,
    first_validation=100,
    validate_every=1000,
    probe_sets=20,
    probe_per_set=256,
    probe_seed=20261128,
    scheduler_min_step=10000,
    lr_patience=8,
    lr_factor=0.2,
    min_lr=5e-6,
    scheduler_relative_improvement=0.002,
    smooth_points=3,
    minimum_stop_step=30000,
    flat_points=20,
    flat_relative_tolerance=0.01,
    flat_bootstrap=2000,
    flat_consecutive=2,
    target_drift_tolerance=0.005,
    curve_range_tolerance=0.03,
    best_minimum_step=20000,
    matched_update_checkpoint=20000,
    final_widths=[128, 512],
    depth_cap=96,
    search_probe_every=5000,
    gpu_reserve_gib=12,
    minimum_free_data_gib=5,
)
# No maximum update count: allocation expiry is a restart, not convergence.


def run_name(arm, seed):
    assert arm in ARMS and seed in SEEDS
    return f"n16_{arm}_s{seed}"
