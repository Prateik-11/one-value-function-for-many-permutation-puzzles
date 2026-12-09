"""Validation-driven LR changes and conservative, restartable plateau decisions."""

import numpy as np
from permutation_puzzles.scaling.config import SETTINGS as S


def initial_state():
    return dict(
        lr=S["lr"],
        best_smoothed=None,
        bad_points=0,
        reductions=[],
        last_reduction_step=0,
        flat_confirmations=0,
    )


def current_lr(state, step):
    return state["lr"] * min(1.0, (step + 1) / S["warmup"])


def flat_evidence(rows, state):
    if len(rows) < S["flat_points"]:
        return dict(flat=False, reason="insufficient validation history")
    recent = rows[-S["flat_points"] :]
    step = recent[-1]["step"]
    if (
        step < S["minimum_stop_step"]
        or state["lr"] > S["min_lr"]
        or recent[0]["step"] <= state["last_reduction_step"]
    ):
        return dict(
            flat=False, reason="minimum horizon or final-LR window not satisfied"
        )
    rng = np.random.default_rng(41181)
    scores = {}
    all_flat = True
    for key in ("total", "excess"):
        matrix = np.asarray([r["validation"]["per_set"][key] for r in recent])
        half = len(matrix) // 2
        early, late = matrix[:half].mean(0), matrix[half:].mean(0)
        draw = rng.integers(0, len(early), (S["flat_bootstrap"], len(early)))
        change = (early[draw].mean(1) - late[draw].mean(1)) / np.maximum(
            early[draw].mean(1), 1e-12
        )
        low, high = np.quantile(change, [0.025, 0.975]).tolist()
        smooth = np.convolve(matrix.mean(1), np.ones(5) / 5, mode="valid")
        span = float((smooth.max() - smooth.min()) / max(smooth.mean(), 1e-12))
        passed = (
            low >= -S["flat_relative_tolerance"]
            and high <= S["flat_relative_tolerance"]
            and span <= S["curve_range_tolerance"]
        )
        scores[key] = dict(
            relative_improvement_interval=[low, high],
            smoothed_relative_range=span,
            passed=passed,
        )
        all_flat = all_flat and passed
    drift = max(r["validation"]["relative_target_drift"] for r in recent[-5:])
    all_flat = all_flat and drift <= S["target_drift_tolerance"]
    return dict(
        flat=bool(all_flat),
        window=[recent[0]["step"], step],
        losses=scores,
        maximum_recent_relative_target_drift=float(drift),
    )


def observe(state, rows):
    """Mutates checkpointed state once per completed validation observation."""
    step = rows[-1]["step"]
    score = float(
        np.mean([r["validation"]["excess"] for r in rows[-S["smooth_points"] :]])
    )
    event = None
    best = state["best_smoothed"]
    if best is None or score < best * (1 - S["scheduler_relative_improvement"]):
        state["best_smoothed"] = score
        state["bad_points"] = 0
    else:
        state["bad_points"] += 1
    if (
        step >= S["scheduler_min_step"]
        and state["bad_points"] >= S["lr_patience"]
        and state["lr"] > S["min_lr"]
    ):
        old = state["lr"]
        state["lr"] = max(S["min_lr"], old * S["lr_factor"])
        event = dict(
            step=step, old_lr=old, new_lr=state["lr"], smoothed_validation_excess=score
        )
        state["reductions"].append(event)
        state["last_reduction_step"] = step
        state["bad_points"] = 0
        state["best_smoothed"] = score
        state["flat_confirmations"] = 0
    evidence = flat_evidence(rows, state)
    state["flat_confirmations"] = (
        state["flat_confirmations"] + 1 if evidence["flat"] else 0
    )
    evidence["consecutive_confirmations"] = state["flat_confirmations"]
    evidence["converged"] = state["flat_confirmations"] >= S["flat_consecutive"]
    evidence["lr_event"] = event
    return evidence
