"""Frozen-model value curves and Bellman/edge residuals on paired states."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from .io import ROOT, save_json, digest, sources
from .data import cohort
from .experiment import configure, load_model
from .inverse_moves import inverse_closed
from .value_iteration import pad_sets, value_of, successor_values
from .sampling import walk
from .uniform_sampling import uniform_permutations
from .checkpoint import StopRequest, InterruptedRun


@torch.no_grad()
def inspect(model, states, p, m, chunk):
    pp = p.expand(len(states), -1, -1)
    mm = m.expand(len(states), -1)
    v = value_of(model, states, pp, mm, chunk=chunk).float()
    _, sv = successor_values(model, states, pp, mm, chunk)
    goal = (states == torch.arange(states.shape[-1], device=states.device)).all(1)
    target = torch.where(goal, 0.0, 1 + sv.clamp(min=0).amin(1))
    gap = (sv - v[:, None]).abs()[mm]
    top = sv.topk(2, largest=False).values
    return dict(
        count=len(v),
        value=float(v.mean()),
        value_std=float(v.std(unbiased=False)),
        residual=float((v - target).mean()),
        residual_mae=float((v - target).abs().mean()),
        top2=float((top[:, 1] - top[:, 0]).mean()),
        successor_spread=float(
            (sv.masked_fill(~mm, -torch.inf).amax(1) - top[:, 0]).mean()
        ),
        edge_violation=float((gap > 1).float().mean()),
        edge_penalty=float((gap - 1).relu().square().mean()),
    )


@torch.no_grad()
def run(config, output, device):
    configure(device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    ident = dict(
        config=config,
        sources=sources(),
        torch=torch.__version__,
        weights={
            name: digest(ROOT / spec["weights"])
            for name, spec in config["models"].items()
        },
    )
    if (output / "identity.json").exists():
        assert json.loads((output / "identity.json").read_text()) == ident
    else:
        save_json(output / "identity.json", ident)
    cases = cohort("development")
    p, m = pad_sets([inverse_closed(row) for row in cases["sets"]], 16, device)
    models = {
        name: load_model(
            json.loads((ROOT / spec["config"]).read_text()),
            ROOT / spec["weights"],
            device,
        )
        for name, spec in config["models"].items()
    }
    stop = StopRequest()
    stop.install()
    for owner in range(len(p)):
        stop.check()
        path = output / f"set_{owner:03d}.json"
        if path.exists():
            continue
        pp, mm = p[owner : owner + 1], m[owner : owner + 1]
        batch = config["samples"]
        gen = torch.Generator(device=device).manual_seed(config["seed"] + owner)
        states = {
            str(d): walk(
                pp.expand(batch, -1, -1),
                mm.expand(batch, -1),
                torch.full((batch,), d, device=device),
                gen,
                True,
            )
            for d in config["lengths"]
        }
        states["uniform"] = uniform_permutations(batch, 16, device, gen)
        result = {}
        for name, model in models.items():
            stop.check()
            result[name] = {
                key: inspect(model, s, pp, mm, config["value_chunk"])
                for key, s in states.items()
            }
        save_json(path, result)
        print(f"Move set {owner + 1}/{len(p)}", flush=True)
    rows = [
        json.loads((output / f"set_{i:03d}.json").read_text()) for i in range(len(p))
    ]
    merged = {}
    for name in models:
        merged[name] = {}
        for length in rows[0][name]:
            values = [r[name][length] for r in rows]
            merged[name][length] = {
                key: float(np.mean([v[key] for v in values]))
                for key in values[0]
                if key != "count"
            }
            merged[name][length]["count"] = sum(v["count"] for v in values)
    save_json(output / "curves.json", merged)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/value_diagnostics.json"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    try:
        run(json.loads(args.config.read_text()), args.output, args.device)
    except InterruptedRun as exc:
        print(exc)
        raise SystemExit(75)


if __name__ == "__main__":
    main()
