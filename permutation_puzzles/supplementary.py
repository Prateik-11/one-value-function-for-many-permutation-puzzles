"""Run the exact-distance, conditioning, contrastive and staged appendix experiments."""

import argparse, fcntl, json
from pathlib import Path
import torch
from .io import ROOT, save_json, digest, sources
from .data import load_json, verify
from .experiment import configure
from .checkpoint import StopRequest, InterruptedRun


def load_pool(name):
    path = ROOT / "datasets" / (name + ".json.gz")
    assert digest(path) == load_json(ROOT / "datasets/manifest.json")[path.name]
    pool = load_json(path)
    verify(path, pool, len(pool[0][0]))
    return pool


def run(config, output, device="cuda"):
    configure(device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    stop = StopRequest()
    stop.install()
    from .supplementary_checkpoint import Progress

    identity = dict(
        config=config,
        sources=sources(),
        torch=torch.__version__,
        pool_sha256=digest(ROOT / f"datasets/{config['pool']}.json.gz"),
    )
    if config["backend"] == "staged":
        identity["baseline_sha256"] = digest(ROOT / config["baseline"])
    if config["backend"] == "instance":
        identity["initial_checkpoint_sha256"] = digest(ROOT / config["checkpoint"])
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "identity.json").exists():
            assert load_json(output / "identity.json") == identity
        else:
            save_json(output / "identity.json", identity)
        if config["backend"] == "small":
            from .small_puzzles import run_small

            run_small(config, output, device, stop, identity)
            return
        if config["backend"] == "instance":
            from .small_puzzles import run_instance

            run_instance(config, output, device, stop)
            return
        if config["backend"] == "memorization":
            from .memorization import run

            run(config, output, device, stop)
            return
        pool = load_pool(config["pool"])
        if config["backend"] == "staged":
            from .staged import train_stage, evaluate

            stages = []
            for stage in range(3):
                folder = output / f"stage{stage + 1}"
                folder.mkdir(exist_ok=True)
                if not (folder / "results.json").exists():
                    r = train_stage(
                        stage,
                        pool,
                        config["test_sets"],
                        config["updates"],
                        config["settings"],
                        torch.device(device),
                        progress=Progress(folder / "latest.pt", stop),
                    )
                    save_result(folder, r)
                stages.append(load_json(folder / "results.json"))
            if not (output / "evaluation.json").exists():
                stop.check()
                r = evaluate(
                    [
                        (output / f"stage{i + 1}/model.pt").read_bytes()
                        for i in range(3)
                    ],
                    [r["num_classes"] for r in stages],
                    (ROOT / config["baseline"]).read_bytes(),
                    config["baseline_classes"],
                    pool,
                    config["test_sets"],
                    config["per_set"],
                    config["widths"],
                    torch.device(device),
                    stage_flags=config["settings"]["stage_flags"],
                )
                save_json(output / "evaluation.json", r)
        else:
            if config["backend"] == "exact":
                from .exact_experiments import run_arm
            elif config["backend"] == "contrastive":
                from .contrastive import run_arm
            elif config["backend"] == "cycle":
                from .cycle_features import register

                register()
                from .exact_experiments import run_arm
            else:
                raise ValueError(config["backend"])
            for spec in config["runs"]:
                folder = output / spec["arm"]
                folder.mkdir(exist_ok=True)
                if (folder / "results.json").exists():
                    continue
                stop.check()
                r = run_arm(
                    spec["arm"],
                    pool,
                    config["test_sets"],
                    spec["updates"],
                    spec["settings"],
                    torch.device(device),
                    progress=Progress(folder / "latest.pt", stop),
                )
                save_result(folder, r)


def save_result(folder, result):
    path = folder / "model.pt"
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(result.pop("weights"))
    tmp.replace(path)
    save_json(folder / "results.json", result)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", type=Path, required=True)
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
