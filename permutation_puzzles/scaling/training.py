"""Train until the declared validation plateau; every stop resumes exact progress."""

import json
import os
import random
import time
import numpy as np
import torch
from permutation_puzzles.checkpoint import atomic_save, load_checkpoint, InterruptedRun
from permutation_puzzles.scaling.config import DATA, REPORT, SETTINGS as S, run_name
from permutation_puzzles.scaling.common import identity, save_json
from permutation_puzzles.scaling.optimization import make_models, update, evaluate_probe
from permutation_puzzles.scaling.convergence import initial_state, current_lr, observe
from permutation_puzzles.scaling.evaluation import search


def rng_state():
    return dict(
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all(),
        numpy=np.random.get_state(),
        python=random.getstate(),
    )


def restore_rng(saved):
    torch.set_rng_state(saved["torch"])
    torch.cuda.set_rng_state_all(saved["cuda"])
    np.random.set_state(saved["numpy"])
    random.setstate(saved["python"])


def train(arm, seed, pool, stop):
    run = run_name(arm, seed)
    folder = DATA / "runs" / run
    folder.mkdir(parents=True, exist_ok=True)
    ident = identity(arm, seed)
    net, target, optimizer = make_models(arm, seed, pool)
    parameters = sum(p.numel() for p in net.parameters())
    saved_path = folder / "latest.pt"
    state = dict(
        step=0,
        training=[],
        validations=[],
        bucket=[],
        controller=initial_state(),
        previous_targets=None,
        previous_train_targets=None,
        best_score=None,
        best_step=None,
        phase="training",
        seconds=0.0,
        training_seconds=0.0,
        validation_seconds=0.0,
        plateau=None,
        matched_search=None,
        final_search=None,
        best_search=None,
    )
    if saved_path.exists():
        saved = load_checkpoint(saved_path)
        assert saved["identity"] == ident, "Source, config, environment or data changed"
        net.load_state_dict(saved["net"])
        target.load_state_dict(saved["target"])
        optimizer.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"])
        state = saved["state"]
        print(
            f"RESUMED {run} step {state['step']}, phase {state['phase']}, LR {state['controller']['lr']}",
            flush=True,
        )
    else:
        save_json(folder / "identity.json", ident)
    attempt = dict(
        job=os.environ.get("SLURM_JOB_ID"),
        restart=os.environ.get("SLURM_RESTART_COUNT", "0"),
        gpu=torch.cuda.get_device_name(),
        node=__import__("socket").gethostname(),
        resume_step=state["step"],
        started=time.time(),
    )
    with (folder / "attempts.jsonl").open("a") as handle:
        handle.write(json.dumps(attempt) + "\n")
    began = time.monotonic()
    previous_seconds = state["seconds"]

    def save():
        state["seconds"] = previous_seconds + time.monotonic() - began
        atomic_save(
            dict(
                identity=ident,
                net=net.state_dict(),
                target=target.state_dict(),
                optimizer=optimizer.state_dict(),
                state=state,
                rng=rng_state(),
            ),
            saved_path,
        )

    def weights(path):
        atomic_save(
            dict(
                model=net.state_dict(),
                arm=arm,
                seed=seed,
                step=state["step"],
                parameters=parameters,
                identity=ident,
            ),
            path,
        )

    def publish():
        progress = dict(
            run=run,
            arm=arm,
            seed=seed,
            parameters=parameters,
            step=state["step"],
            phase=state["phase"],
            seconds=previous_seconds + time.monotonic() - began,
            training_seconds=state["training_seconds"],
            validation_seconds=state["validation_seconds"],
            controller=state["controller"],
            plateau=state["plateau"],
            best_step=state["best_step"],
            training=state["training"],
            validations=state["validations"],
            matched_search=state["matched_search"],
            final_search=state["final_search"],
            best_search=state["best_search"],
            attempts=[
                json.loads(x)
                for x in (folder / "attempts.jsonl").read_text().splitlines()
            ],
        )
        save_json(folder / "progress.json", progress)
        save_json(REPORT / f"{run}.json", progress)
        from permutation_puzzles.plotting import scaling_curves

        scaling_curves(progress, folder / "curves.pdf")

    print(
        f"{run}: {parameters:,} parameters on {attempt['gpu']}; validation-driven, no fixed training horizon.",
        flush=True,
    )
    try:
        while state["phase"] in ("training", "validation", "matched_evaluation"):
            stop.check()
            if state["phase"] == "training":
                step = state["step"]
                tick = time.monotonic()
                metrics = update(
                    net,
                    target,
                    optimizer,
                    pool,
                    step,
                    seed,
                    current_lr(state["controller"], step),
                )
                state["training_seconds"] += time.monotonic() - tick
                state["bucket"].append(metrics)
                state["step"] += 1
                step = state["step"]
                if step <= 2 or step == S["first_validation"] + 1:
                    print(
                        f"Optimizer update {step}: loss={metrics['total']:.6f}, excess={metrics['excess']:.6f}",
                        flush=True,
                    )
                    save()
                if step % S["log_every"] == 0:
                    bucket = state["bucket"]
                    row = {k: float(np.mean([b[k] for b in bucket])) for k in bucket[0]}
                    row.update(
                        step=step,
                        training_seconds=state["training_seconds"],
                        peak_gpu_gib=torch.cuda.max_memory_allocated() / 2**30,
                    )
                    state["training"].append(row)
                    state["bucket"] = []
                    print(json.dumps(row), flush=True)
                    save_json(folder / "heartbeat.json", row)
                if step == S["first_validation"] or step % S["validate_every"] == 0:
                    state["phase"] = "validation"
                if step % S["save_every"] == 0 or state["phase"] == "validation":
                    save()
            if state["phase"] == "validation":
                step = state["step"]
                tick = time.monotonic()
                val, yt = evaluate_probe(
                    net,
                    target,
                    pool,
                    pool["validation_probe"],
                    state["previous_targets"],
                )
                seen, ys = evaluate_probe(
                    net,
                    target,
                    pool,
                    pool["train_probe"],
                    state["previous_train_targets"],
                )
                row = dict(
                    step=step,
                    validation=val,
                    train_probe=seen,
                    lr=state["controller"]["lr"],
                )
                if step % S["search_probe_every"] == 0:
                    row["development_search"] = search(
                        net,
                        pool,
                        folder / "probes" / str(step),
                        "development",
                        stop,
                        [128],
                    )
                # Commit a validation observation only after every part succeeds.
                state["previous_targets"] = yt
                state["previous_train_targets"] = ys
                state["validations"].append(row)
                state["validation_seconds"] += time.monotonic() - tick
                state["plateau"] = observe(state["controller"], state["validations"])
                score = float(
                    np.mean(
                        [
                            r["validation"]["excess"]
                            for r in state["validations"][-S["smooth_points"] :]
                        ]
                    )
                )
                if step >= S["best_minimum_step"] and (
                    state["best_score"] is None or score < state["best_score"]
                ):
                    state["best_score"] = score
                    state["best_step"] = step
                    weights(folder / "best_validation.pt")
                print(
                    f"VALIDATION {step}: total={val['total']:.6f}, excess={val['excess']:.6f}, LR={state['controller']['lr']}; {json.dumps(state['plateau'])}",
                    flush=True,
                )
                state["phase"] = "training"
                if state["plateau"]["converged"]:
                    state["phase"] = "final_evaluation"
                    weights(folder / "converged.pt")
                elif step == S["matched_update_checkpoint"]:
                    weights(folder / "step20000.pt")
                    state["phase"] = "matched_evaluation"
                save()
                publish()
            if state["phase"] == "matched_evaluation":
                state["matched_search"] = search(
                    net,
                    pool,
                    folder / "evaluation_20000",
                    "historical",
                    stop,
                    S["final_widths"],
                )
                state["phase"] = "training"
                save()
                publish()
        if state["phase"] == "final_evaluation":
            assert state["plateau"]["converged"]
            state["final_search"] = {
                bank: search(
                    net,
                    pool,
                    folder / "evaluation_converged",
                    bank,
                    stop,
                    S["final_widths"],
                )
                for bank in ("historical", "locked")
            }
            state["phase"] = "best_evaluation"
            save()
            publish()
        if state["phase"] == "best_evaluation":
            # Preserve latest.pt's online/target/optimizer at the final training update.
            final = {k: v.detach().clone() for k, v in net.state_dict().items()}
            best = load_checkpoint(folder / "best_validation.pt")
            net.load_state_dict(best["model"])
            try:
                state["best_search"] = {
                    bank: search(
                        net,
                        pool,
                        folder / "evaluation_best_validation",
                        bank,
                        stop,
                        S["final_widths"],
                    )
                    for bank in ("historical", "locked")
                }
            finally:
                net.load_state_dict(final)
            state["phase"] = "complete"
            save()
            publish()
            save_json(
                folder / "complete.json",
                dict(
                    step=state["step"],
                    plateau=state["plateau"],
                    final_search=state["final_search"],
                    best_search=state["best_search"],
                ),
            )
        assert state["phase"] == "complete"
        print(f"COMPLETE {run}: validation plateau at {state['step']}", flush=True)
    except InterruptedRun:
        save()
        publish()
        raise
