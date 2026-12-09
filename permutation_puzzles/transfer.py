"""Paired transfer training, interruption-safe checkpoints, and held-out search."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import time

import numpy as np
import torch
from scipy.stats import spearmanr

from permutation_puzzles.checkpoint import (
    InterruptedRun,
    StopRequest,
    atomic_save,
    load_checkpoint,
)
from permutation_puzzles.permutations import rank
from permutation_puzzles.relnet import cycle_type
from permutation_puzzles.transfer_config import CONFIG, ROOT, STORE, REPORT
from permutation_puzzles.transfer_data import energy, file_hash, write_json
from permutation_puzzles.transfer_model import TransferNet


class Instances:
    def __init__(self, task, split, *, smoke=False, count=None, states=None):
        self.task = task
        folder = STORE / ("pilot_data" if smoke else "data") / task
        complete = json.loads((folder / "complete.json").read_text())
        assert complete["specification"] == {
            "task": task,
            "config": CONFIG,
            "smoke": smoke,
        }
        rows = [r for r in complete["files"] if r["split"] == split]
        if count is not None:
            rows = rows[:count]
            assert len(rows) == count
        self.raw = []
        for row in rows:
            path = folder / row["path"]
            assert file_hash(path) == row["sha256"]
            with np.load(path) as z:
                self.raw.append({key: z[key].copy() for key in z.files})
        self.ids = [r["path"] for r in rows]
        self.n = self.raw[0]["states"].shape[-1]
        self.moves = torch.tensor(
            np.stack([r["moves"] for r in self.raw]), device="cuda", dtype=torch.long
        )
        self.mask = torch.ones(self.moves.shape[:2], device="cuda", dtype=torch.bool)
        self.features = cycle_type(self.moves)
        self.a = torch.tensor(np.stack([r["a"] for r in self.raw]), device="cuda")
        self.b = torch.tensor(np.stack([r["b"] for r in self.raw]), device="cuda")
        # A spread subset preserves the near-minimum/random mixture at both budgets.
        take = np.linspace(
            0,
            CONFIG["states_per_instance"] - 1,
            states or CONFIG["states_per_instance"],
            dtype=int,
        )
        self.states = torch.tensor(
            np.stack([r["states"][take] for r in self.raw]),
            device="cuda",
            dtype=torch.long,
        )
        self.labels = torch.tensor(
            np.stack([r["labels"][take] for r in self.raw]), device="cuda"
        )
        self.scale = self.labels.std().clamp_min(0.01)

    def predict(self, model, states, owner):
        return model(
            states,
            self.moves[owner],
            self.mask[owner],
            self.a[owner],
            self.b[owner],
            self.features[owner],
        )


@torch.no_grad()
def regression(model, dataset):
    model.eval()
    states = dataset.states.flatten(0, 1)
    owners = torch.arange(len(dataset.raw), device="cuda").repeat_interleave(
        dataset.states.shape[1]
    )
    outputs = []
    for start in range(0, len(states), CONFIG["batch"]):
        outputs.append(
            dataset.predict(
                model,
                states[start : start + CONFIG["batch"]],
                owners[start : start + CONFIG["batch"]],
            )
            .float()
            .cpu()
        )
    predictions = torch.cat(outputs).numpy().reshape(dataset.labels.shape)
    labels = dataset.labels.cpu().numpy()
    correlations = [
        float(spearmanr(a, b).statistic)
        for a, b in zip(predictions, labels)
        if np.ptp(a) > 1e-9 and np.ptp(b) > 1e-9
    ]
    return {
        "mse": float(np.mean((predictions - labels) ** 2)),
        "mae": float(np.mean(abs(predictions - labels))),
        "within_instance_spearman": float(np.mean(correlations))
        if correlations
        else None,
        "instances_with_defined_correlation": len(correlations),
    }


@torch.no_grad()
def search(model, dataset, method, stop):
    """24 full-neighborhood expansions per start; keep incumbent and avoid revisits.

    For optimization, exact_energy is the same tabu walk with the true objective.
    No known optimum or teacher value is exposed to a learned score.
    """
    assert method in ("learned", "zero_shot", "exact_energy", "routing_bound")
    starts = CONFIG["search_starts"]
    states = np.concatenate([r["states"][-starts:] for r in dataset.raw]).astype(
        np.int64
    )
    owner = np.repeat(np.arange(len(dataset.raw)), starts)
    moves = np.stack([dataset.raw[i]["moves"] for i in owner])
    seen = [{tuple(s)} for s in states]
    best = np.full(len(states), np.inf)
    solution_steps = np.full(len(states), -1, dtype=int)
    initial = states.copy()
    route_tables = []
    if method == "routing_bound":
        from scipy.sparse.csgraph import shortest_path

        for raw in dataset.raw:
            adjacency = np.zeros((dataset.n, dataset.n))
            for move in raw["moves"]:
                a, b = np.flatnonzero(move != np.arange(dataset.n))
                adjacency[a, b] = adjacency[b, a] = 1
            route_tables.append(
                shortest_path(adjacency, directed=False, unweighted=True)
            )
    evaluated = np.zeros(len(states), dtype=int)
    start_time = time.monotonic()
    if model is not None:
        model.eval()
    for step in range(CONFIG["search_steps"] + 1):
        stop.check()
        if dataset.task == "tokens":
            solved = (states == np.arange(dataset.n)).all(1)
            solution_steps[(solution_steps < 0) & solved] = step
            active = solution_steps < 0
        else:
            for i in range(len(dataset.raw)):
                sel = owner == i
                best[sel] = np.minimum(
                    best[sel],
                    energy(
                        dataset.task,
                        states[sel],
                        dataset.raw[i]["a"],
                        dataset.raw[i]["b"],
                    ),
                )
            active = np.ones(len(states), bool)
        if step == CONFIG["search_steps"] or not active.any():
            break
        idx = np.flatnonzero(active)
        candidates = np.take_along_axis(states[idx, None, :], moves[idx], axis=2)
        k = candidates.shape[1]
        scores = np.empty(candidates.shape[:2], np.float32)
        if method in ("learned", "zero_shot"):
            tensor = torch.tensor(candidates.reshape(-1, dataset.n), device="cuda")
            groups = torch.tensor(np.repeat(owner[idx], k), device="cuda")
            out = []
            for start in range(0, len(tensor), CONFIG["search_chunk"]):
                part, group = (
                    tensor[start : start + CONFIG["search_chunk"]],
                    groups[start : start + CONFIG["search_chunk"]],
                )
                if method == "zero_shot":
                    value = model.backbone(
                        part, dataset.moves[group], dataset.mask[group]
                    )
                else:
                    value = dataset.predict(model, part, group)
                out.append(value.float().cpu().numpy())
            scores[:] = np.concatenate(out).reshape(len(idx), k)
        else:
            for row, i in enumerate(idx):
                raw = dataset.raw[owner[i]]
                if method == "exact_energy":
                    scores[row] = energy(
                        dataset.task, candidates[row], raw["a"], raw["b"]
                    )
                else:
                    scores[row] = (
                        route_tables[owner[i]][
                            np.arange(dataset.n), candidates[row]
                        ].sum(-1)
                        / 2
                    )
        for row, i in enumerate(idx):
            unmasked = scores[row].copy()
            visited = np.array([tuple(s) in seen[i] for s in candidates[row]])
            scores[row, visited] = np.inf
            if visited.all():
                # Explicit bounded-memory reset when all neighbors were visited.
                seen[i] = {tuple(states[i])}
                scores[row] = unmasked
            choice = scores[row].argmin()
            states[i] = candidates[row, choice]
            seen[i].add(tuple(states[i]))
            evaluated[i] += k
    torch.cuda.synchronize()
    rows = []
    for i, raw in enumerate(dataset.raw):
        sel = owner == i
        row = {
            "instance": dataset.ids[i],
            "family": str(raw["family"]),
            "neighbors_evaluated": evaluated[sel].tolist(),
        }
        if dataset.task == "tokens":
            exact = raw["exact"][rank(initial[sel])]
            used = solution_steps[sel]
            penalized = np.where(used >= 0, used, CONFIG["search_steps"] + 1)
            row.update(
                solved=(used >= 0).tolist(),
                steps=used.tolist(),
                optimal_steps=exact.tolist(),
                penalized_excess_steps=(penalized - exact).tolist(),
            )
        else:
            row.update(
                best=best[sel].tolist(),
                optimum=float(raw["optimum"]),
                relative_gap=(best[sel] / raw["optimum"] - 1).tolist(),
            )
        rows.append(row)
    return {"method": method, "seconds": time.monotonic() - start_time, "rows": rows}


def train_arm(task, arm, budget, seed, smoke, stop):
    protocol = CONFIG["budgets"][budget]
    directory = (
        STORE / ("pilot_runs" if smoke else "runs") / f"{task}_{budget}_{arm}_s{seed}"
    )
    directory.mkdir(parents=True, exist_ok=True)
    source = ROOT / CONFIG["source_weights"]
    data_folder = STORE / ("pilot_data" if smoke else "data") / task
    paths = [
        "permutation_puzzles/transfer_config.py",
        "permutation_puzzles/transfer_data.py",
        "permutation_puzzles/transfer_heldkarp.cpp",
        "permutation_puzzles/transfer_model.py",
        "permutation_puzzles/transfer.py",
        "permutation_puzzles/relnet.py",
        "permutation_puzzles/checkpoint.py",
    ]
    identity = {
        "config": CONFIG,
        "task": task,
        "arm": arm,
        "budget": budget,
        "seed": seed,
        "smoke": smoke,
        "source_weights_sha256": file_hash(source),
        "data_sha256": file_hash(data_folder / "complete.json"),
        "environment": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        },
        "sources": {name: file_hash(ROOT / name) for name in paths},
    }
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == identity, (
            "Run identity changed; use a new run directory"
        )
    else:
        write_json(manifest_path, identity)
        for name in paths:
            destination = directory / "source" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, destination)
    result_path = directory / "result.json"
    if result_path.exists():
        print("ALREADY COMPLETE", directory.name, flush=True)
        return
    with (directory / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        pretrained = torch.load(source, map_location="cpu", weights_only=True)
        if "model" in pretrained:
            pretrained = pretrained["model"]
        model = TransferNet(task, arm, pretrained).cuda()
        training = Instances(
            task,
            "train",
            smoke=smoke,
            count=16 if smoke else protocol["instances"],
            states=protocol["states"],
        )
        validation = Instances(task, "validation", smoke=smoke, states=32)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=CONFIG["lr"],
            weight_decay=CONFIG["weight_decay"],
        )
        generator = torch.Generator(device="cuda").manual_seed(9000 + seed)
        path = directory / "latest.pt"
        history, first, best_mse = [], 0, float("inf")
        elapsed = 0.0
        if path.exists():
            saved = load_checkpoint(path)
            assert saved["identity"] == identity
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            generator.set_state(saved["generator"])
            torch.set_rng_state(saved["cpu_rng"])
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
            history, first, best_mse, elapsed = (
                saved["history"],
                saved["step"],
                saved["best_mse"],
                saved["seconds"],
            )
        steps = CONFIG["pilot_steps"] if smoke else protocol["steps"]
        training_start = time.monotonic()

        def checkpoint(step):
            atomic_save(
                {
                    "identity": identity,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "generator": generator.get_state(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all(),
                    "history": history,
                    "step": step,
                    "best_mse": best_mse,
                    "seconds": elapsed + time.monotonic() - training_start,
                },
                path,
            )

        try:
            for step in range(first, steps + 1):
                if (
                    step == 0 or step == steps or step % CONFIG["validation_every"] == 0
                ) and not any(row["step"] == step for row in history):
                    metrics = regression(model, validation)
                    history.append({"step": step, **metrics})
                    if metrics["mse"] < best_mse:
                        best_mse = metrics["mse"]
                        atomic_save(
                            {"step": step, "model": model.state_dict()},
                            directory / "best.pt",
                        )
                    print(
                        json.dumps(
                            {
                                "event": "validation",
                                "run": directory.name,
                                **history[-1],
                            }
                        ),
                        flush=True,
                    )
                if (
                    step % CONFIG["checkpoint_every"] == 0
                    or step == steps
                    or stop.requested
                ):
                    checkpoint(step)
                stop.check()
                if step == steps:
                    break
                model.train()
                owner = torch.randint(
                    len(training.raw),
                    (CONFIG["batch"],),
                    device="cuda",
                    generator=generator,
                )
                sample = torch.randint(
                    training.states.shape[1],
                    (CONFIG["batch"],),
                    device="cuda",
                    generator=generator,
                )
                target = training.labels[owner, sample]
                prediction = training.predict(
                    model, training.states[owner, sample], owner
                )
                loss = ((prediction - target) / training.scale).square().mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    CONFIG["gradient_clip"],
                )
                optimizer.step()
                if (step + 1) % 10 == 0:
                    print(
                        json.dumps(
                            {
                                "event": "train",
                                "run": directory.name,
                                "step": step + 1,
                                "loss": float(loss),
                                "epochs": (step + 1)
                                * CONFIG["batch"]
                                / (len(training.raw) * training.states.shape[1]),
                                "seconds": time.monotonic() - training_start,
                            }
                        ),
                        flush=True,
                    )
        except InterruptedRun:
            raise
        selected = load_checkpoint(directory / "best.pt")
        model.load_state_dict(selected["model"])
        # Pilot never opens the final test split.
        evaluation = validation if smoke else Instances(task, "test", states=32)
        result = {
            "identity": identity,
            "history": history,
            "selected_step": selected["step"],
            "trainable_parameters": sum(
                p.numel() for p in model.parameters() if p.requires_grad
            ),
            "training_seconds": elapsed + time.monotonic() - training_start,
            "regression": regression(model, evaluation),
            "split": "validation" if smoke else "test",
            "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
            "search": search(model, evaluation, "learned", stop),
        }
        write_json(result_path, result)
        REPORT.mkdir(parents=True, exist_ok=True)
        write_json(
            REPORT / (("pilot_" if smoke else "") + directory.name + ".json"), result
        )
        print("COMPLETE", directory.name, flush=True)


def run_controls(task, smoke, stop):
    directory = STORE / ("pilot_runs" if smoke else "runs")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{task}_controls.json"
    if path.exists():
        return
    dataset = Instances(task, "validation" if smoke else "test", smoke=smoke, states=32)
    source = ROOT / CONFIG["source_weights"]
    results = {}
    if task == "tokens":
        results["routing_bound"] = search(None, dataset, "routing_bound", stop)
        weights = torch.load(source, map_location="cpu", weights_only=True)
        if "model" in weights:
            weights = weights["model"]
        model = TransferNet(task, "pretrained_frozen", weights).cuda()
        results["zero_shot"] = search(model, dataset, "zero_shot", stop)
    else:
        results["exact_energy"] = search(None, dataset, "exact_energy", stop)
    result = {
        "config": CONFIG,
        "task": task,
        "split": "validation" if smoke else "test",
        "methods": results,
        "source_weights_sha256": file_hash(source),
    }
    write_json(path, result)
    write_json(REPORT / (("pilot_" if smoke else "") + task + "_controls.json"), result)
    print("CONTROLS COMPLETE", task, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=CONFIG["tasks"])
    parser.add_argument("--seed", type=int, choices=CONFIG["seeds"], required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--arm", choices=CONFIG["arms"])
    args = parser.parse_args()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    stop = StopRequest()
    stop.install()
    if args.seed == 0:
        run_controls(args.task, args.smoke, stop)
    for budget in ["small"] if args.smoke else CONFIG["budgets"]:
        for arm in [args.arm] if args.arm else CONFIG["arms"]:
            train_arm(args.task, arm, budget, args.seed, args.smoke, stop)


if __name__ == "__main__":
    try:
        main()
    except InterruptedRun as exc:
        print(str(exc), flush=True)
        raise SystemExit(75)
