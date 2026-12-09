"""Add inverse actions while retaining the baseline's states and length budgets."""

from permutation_puzzles.move_sets import est_diameter, key
import numpy as np


def inverse_closed(perms):
    """Unique original moves first, then each missing inverse in original order."""
    n = len(perms[0])
    original = [tuple(p) for p in perms]
    if any(sorted(p) != list(range(n)) for p in original):
        raise ValueError("Every move must be a permutation of the same positions")
    closed = list(dict.fromkeys(original))
    seen = set(closed)
    for p in original:
        inv = [0] * n
        for source, destination in enumerate(p):
            inv[destination] = source
        inv = tuple(inv)
        if inv not in seen:
            seen.add(inv)
            closed.append(inv)
    return [list(p) for p in closed]


def expand_sets(sets):
    expanded = []
    for item in sets:
        perms = inverse_closed(item["perms"])
        analysis = {
            **item["analysis"],
            "diameter_reference": "original_move_set",
            "expanded_estimated_diameter": est_diameter(len(perms[0]), len(perms)),
        }
        # Keep original diameter as the reference used for scramble lengths and
        # solver caps. Fixed eval_states/eval_dist are shared without modification.
        expanded.append({**item, "perms": perms, "analysis": analysis})
    return expanded


def audit_split(training, test):
    train_keys = {key(np.asarray(item["perms"])) for item in training}
    test_keys = {key(np.asarray(item["perms"])) for item in test}
    overlap = train_keys & test_keys
    if overlap:
        raise ValueError(
            f"Inverse closure created {len(overlap)} train/test move-set overlaps"
        )
    return {
        "training_sets": len(training),
        "unique_training_move_sets": len(train_keys),
        "test_sets_including_named": len(test),
        "train_test_overlap": 0,
        "max_training_actions": max(len(s["perms"]) for s in training),
        "max_test_actions": max(len(s["perms"]) for s in test),
    }
