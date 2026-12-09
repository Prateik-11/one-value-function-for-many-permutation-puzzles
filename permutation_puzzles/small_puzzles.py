"""Small-puzzle MLP/RelNet comparisons and per-puzzle adaptation."""

import io
import time
import torch
from .data import load_json, verify
from .io import ROOT, digest, save_json
from .checkpoint import TrainingCheckpoint, atomic_save
from . import value_iteration as vi


def run_small(config, output, device, stop, identity):
    from .move_sets import MAX_DIAMETER, analyze
    from .exact_distances import distance_tables

    if (output / "results.json").exists():
        return
    path = ROOT / f"datasets/{config['pool']}.json.gz"
    assert digest(path) == load_json(ROOT / "datasets/manifest.json")[path.name]
    bank = load_json(path)
    raw, test = bank["candidates"], bank["test"]
    verify(path, raw, 8)
    p, m = vi.pad_sets(raw, 8, device)
    labels = distance_tables(p, m)
    diameter = labels.max(1).values
    keep = (
        ((labels.min(1).values >= 0) & (diameter <= MAX_DIAMETER))
        .nonzero()
        .flatten()[: config["training_sets"]]
    )
    assert len(keep) == config["training_sets"]
    training = [
        dict(
            id=f"train_{i}",
            family="random",
            perms=raw[i],
            analysis=dict(diameter=int(diameter[i])),
        )
        for i in keep.tolist()
    ]
    for row in training[: config["analyze_training_sets"]]:
        stop.check()
        row["analysis"] = analyze(row["perms"])
    result = vi.train(
        vi.Config(**config["config"]),
        training,
        test,
        torch.device(device),
        tables=labels[keep],
        checkpoint=TrainingCheckpoint(output / "checkpoints", identity, stop, 100, 10),
    )
    atomic_save(result.pop("state_dict"), output / "model.pt")
    save_json(output / "results.json", result)


def run_instance(config, output, device, stop):
    from .instance_training import run
    from .uniform_sampling import validate_uniform_move_sets
    from .supplementary import save_result
    from .supplementary_checkpoint import Progress

    if (output / "results.json").exists():
        return
    validate_uniform_move_sets(
        [dict(perms=config["moves"])], config["model_config"]["n"]
    )
    weights = torch.load(
        ROOT / config["checkpoint"], map_location="cpu", weights_only=True
    )
    buffer = io.BytesIO()
    torch.save(weights["model"], buffer)
    r = run(
        config["model_config"],
        config["moves"],
        buffer.getvalue(),
        **config["settings"],
        device=torch.device(device),
        progress=Progress(output / "latest.pt", stop),
    )
    save_result(output, r)
