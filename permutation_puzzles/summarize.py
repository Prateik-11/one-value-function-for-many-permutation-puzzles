"""Regenerate compact tables and figures from archived per-start measurements."""

import argparse, csv, json
from pathlib import Path
import numpy as np
from .io import ROOT, save_json


def scalar_reruns(records):
    """Keep the three indexed-sampling reruns separate from the historical model."""
    lookup = {(r["model"], r["cohort"], r["beam"]): r for r in records}
    rows = []
    for width in (16, 128, 512):
        runs = [
            lookup[f"fourier_scalar_seed{seed}", "development", width]
            for seed in range(3)
        ]
        rates = np.array([100 * r["solved"] / r["count"] for r in runs])
        rows.append(
            dict(
                model="fourier_scalar_reruns",
                cohort="development",
                beam=width,
                configs=[r["config"] for r in runs],
                seeds=rates.tolist(),
                mean_percent=float(rates.mean()),
                sample_sd_percent=float(rates.std(ddof=1)),
            )
        )
    return rows


def factorial(records):
    """Paired seed and move-set bootstrap, preserving starts within a move set."""
    lookup = {(r["model"], r["cohort"], r["beam"]): r for r in records}
    conditions = [
        "fourier_mse",
        "fourier_mse_lipschitz",
        "fourier_hl_gauss",
        "fourier_hl_gauss_lipschitz",
        "directed_hl_gauss",
        "directed_hl_gauss_lipschitz",
    ]
    arrays, table = {}, []
    for name in conditions:
        lengths = [
            lookup[name + (f"_seed{s}" if s else ""), "development", 512]["lengths"]
            for s in range(3)
        ]
        solved = np.array(lengths).reshape(3, 100, 10) >= 0
        arrays[name] = solved.astype(float)
        rates = solved.mean((1, 2)) * 100
        table.append(
            dict(
                model=name,
                seeds=rates.tolist(),
                mean_percent=float(rates.mean()),
                sample_sd_percent=float(rates.std(ddof=1)),
            )
        )

    def interval(delta):
        d = delta.mean(-1)
        rng = np.random.default_rng(7031)
        seeds = rng.integers(3, size=(2000, 3))
        sets = rng.integers(100, size=(2000, 100))
        boot = d[seeds[:, :, None], sets[:, None, :]].mean((1, 2)) * 100
        return dict(
            mean_difference_pp=float(d.mean() * 100),
            paired_seed_moveset_ci95_pp=np.quantile(boot, [0.025, 0.975]).tolist(),
        )

    mse, ml, hl, hll, direct, dl = [arrays[k] for k in conditions]
    effects = {
        name: interval(d)
        for name, d in [
            ("lip_on_mse", ml - mse),
            ("lip_on_hl", hll - hl),
            ("directed_lip_on_hl", dl - direct),
            ("hl_lip_interaction", hll - hl - ml + mse),
            ("inverse_closure_effect_on_lip_gain", hll - hl - dl + direct),
        ]
    }
    return table, effects


def summarize(output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = json.loads((ROOT / "results/search_results.json").read_text())
    table, effects = factorial(records)
    reruns = scalar_reruns(records)
    save_json(output / "scalar_reruns.json", reruns)
    save_json(output / "objective_table.json", [reruns[-1], *table])
    save_json(output / "factorial_effects.json", effects)
    reference = json.loads((ROOT / "results/factorial_effects.json").read_text())
    for key in effects:
        for metric in effects[key]:
            np.testing.assert_allclose(
                effects[key][metric], reference[key][metric], atol=1e-10
            )
    lines = ["| Objective | Mean ± SD (%) | Seeds 0 / 1 / 2 (%) |", "|---|---:|---|"]
    for r in [reruns[-1], *table]:
        lines.append(
            f"| {r['model']} | {r['mean_percent']:.1f} ± {r['sample_sd_percent']:.1f} | "
            + " / ".join(f"{v:.1f}" for v in r["seeds"])
            + " |"
        )
    (output / "objectives.md").write_text("\n".join(lines) + "\n")
    rows = []
    for r in sorted(records, key=lambda r: (r["model"], r["cohort"], r["beam"])):
        lengths = np.asarray(r["lengths"])
        assert len(lengths) == r["count"] and int((lengths >= 0).sum()) == r["solved"]
        nodes = r["nodes"]
        rows.append(
            dict(
                model=r["model"],
                cohort=r["cohort"],
                beam=r["beam"],
                solved=r["solved"],
                count=r["count"],
                solve_percent=100 * r["solved"] / r["count"],
                mean_length=float(lengths[lengths >= 0].mean())
                if (lengths >= 0).any()
                else None,
                mean_nodes=float(np.mean(nodes)) if nodes is not None else None,
            )
        )
    with (output / "search.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
    for model, label in [
        ("fourier_scalar", "FourierNet, scalar"),
        ("fourier_hl_gauss_lipschitz", "FourierNet, HL-Gauss + Lipschitz"),
    ]:
        vals = sorted(
            [
                r
                for r in rows
                if r["model"] == model
                and r["cohort"] == "development"
                and r["mean_nodes"] is not None
            ],
            key=lambda r: r["beam"],
        )
        ax.plot(
            [r["mean_nodes"] for r in vals],
            [r["solve_percent"] for r in vals],
            "o-",
            label=label,
        )
    ax.set(xlabel="Mean generated successors per start", ylabel="Starts solved (%)")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.savefig(output / "search_compute.pdf")
    plt.close(fig)
    features = json.loads((ROOT / "datasets/fresh_features.json").read_text())
    assert len(features) == 400
    strata = []
    for model in sorted({r["model"] for r in records}):
        bank = {
            r["cohort"]: r
            for r in records
            if r["model"] == model
            and r["beam"] == 512
            and r["cohort"] in ("fresh_a", "fresh_b")
        }
        if len(bank) != 2:
            continue
        solved = (
            np.array(bank["fresh_a"]["lengths"] + bank["fresh_b"]["lengths"]).reshape(
                400, 5
            )
            >= 0
        )
        for label, predicate in [
            ("1", lambda x: x == 1),
            ("2", lambda x: x == 2),
            ("3+", lambda x: x is not None and x >= 3),
            ("not found", lambda x: x is None),
        ]:
            select = np.array([predicate(f["fine_control_depth"]) for f in features])
            count = int(select.sum()) * 5
            strata.append(
                dict(
                    model=model,
                    fine_control_depth=label,
                    sets=int(select.sum()),
                    starts=count,
                    solved=int(solved[select].sum()),
                    solve_rate=float(solved[select].mean()) if count else None,
                )
            )
    save_json(output / "fine_control.json", strata)
    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    labels = ["MSE", "MSE + Lipschitz", "HL-Gauss", "HL-Gauss + Lipschitz"]
    ax.bar(
        labels,
        [r["mean_percent"] for r in table[:4]],
        yerr=[r["sample_sd_percent"] for r in table[:4]],
        capsize=4,
    )
    ax.set(ylabel="Uniform starts solved (%)", ylim=(0, 100))
    ax.tick_params(axis="x", labelsize=8)
    fig.savefig(output / "objective_factorial.pdf")
    plt.close(fig)
    diagnostics = json.loads((ROOT / "results/value_diagnostics.json").read_text())
    fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
    for name, label in [
        ("fourier_scalar", "Squared error, historical"),
        ("fourier_mse", "Squared error, matched"),
        ("fourier_hl_gauss_lipschitz", "HL-Gauss + Lipschitz"),
    ]:
        curves = diagnostics["models"][name]["curves"]
        lengths = sorted(int(k) for k in curves if k.isdigit())
        ax.plot(lengths, [curves[str(k)]["value"] for k in lengths], "-o", label=label)
    ax.set(
        xscale="log", xlabel="Scramble length (moves)", ylabel="Mean predicted value"
    )
    ax.axhline(13.36, ls=":", color="black", label="Uniform mean-distance lower bound")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.savefig(output / "value_plateau.pdf")
    plt.close(fig)
    print(
        f"Wrote {len(rows)} search records and {len(strata)} difficulty groups to {output}"
    )


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    summarize(a.output)


if __name__ == "__main__":
    main()
