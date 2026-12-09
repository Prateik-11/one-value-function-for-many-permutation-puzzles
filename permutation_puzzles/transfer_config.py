"""Fixed protocol for backbone transfer; independent of the n16 training runtime."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "data/transfer"
REPORT = ROOT / "outputs/transfer"
CONFIG = {
    "version": 2,
    "source_run": "relnet",
    "source_weights": "weights/relnet.pt",
    "tasks": {
        "tokens": {"n": 8},
        "qap": {"n": 8},
        "tsp": {"n": 16, "families": ["euclidean", "random_symmetric"]},
    },
    "data_seed": 2026111401,
    "instances": {"train": 128, "validation": 32, "test": 64},
    "states_per_instance": 128,
    "optimization_teacher_steps": 12,
    "seeds": [0, 1, 2],
    "arms": ["scratch", "finetune", "random_frozen", "pretrained_frozen"],
    "budgets": {
        "small": {"instances": 16, "states": 64, "steps": 1000},
        "large": {"instances": 128, "states": 128, "steps": 2000},
    },
    "batch": 512,
    "lr": 0.0003,
    "weight_decay": 0.0001,
    "checkpoint_every": 100,
    "validation_every": 250,
    "gradient_clip": 1.0,
    "dim": 128,
    "layers": 4,
    "heads": 4,
    "pair_dim": 32,
    "search_starts": 4,
    "search_steps": 24,
    "search_chunk": 512,
    "pilot_steps": 40,
    "bootstrap_seed": 2026111402,
    "bootstrap_replicates": 10000,
}
