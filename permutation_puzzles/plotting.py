"""Export publication-ready figures without a display server."""

from pathlib import Path
import numpy as np


def scaling_curves(progress, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    rows = progress["validations"]
    for ax, key, title in zip(
        axes,
        ("total", "excess"),
        ("Cross entropy + penalty", "KL divergence + penalty"),
    ):
        for split, label in [
            ("train_probe", "Training puzzles"),
            ("validation", "Validation puzzles"),
        ]:
            x = [r["step"] for r in rows]
            y = [max(r[split][key], 1e-12) for r in rows]
            ax.semilogy(x, y, label=label)
        ax.set(xlabel="Optimizer updates", ylabel=title)
        ax.grid(alpha=0.2)
        ax.legend()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)
