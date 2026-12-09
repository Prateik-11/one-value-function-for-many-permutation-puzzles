"""Exactly half uniform states and half baseline scrambles per training batch."""

from contextlib import contextmanager

import torch

from permutation_puzzles.value_iteration import scramble as baseline_scramble
from permutation_puzzles.uniform_sampling import (
    uniform_permutations,
    validate_uniform_move_sets,
)


def mixed_training_states(perms, mask, lengths, gen):
    """Preserve the baseline's scramble RNG stream; replace a random half of rows.

    Generate every baseline scramble before replacement so future move-set draws
    stay paired with the corresponding all-scramble condition. Row selection and
    Fisher-Yates shuffles use the separate global Torch RNG, already checkpointed.
    Uniform examples can coincide with scramble states; the split counts sampling
    methods, not distinct resulting permutations.
    """
    batch = len(perms)
    if batch < 2 or batch % 2:
        raise ValueError("An exact 50-50 mixture requires a positive, even batch size")
    states = baseline_scramble(perms, mask, lengths, gen)
    uniform_rows = torch.randperm(batch, device=perms.device)[: batch // 2]
    states[uniform_rows] = uniform_permutations(
        batch // 2, perms.shape[-1], perms.device
    )
    return states


mixed_training_states.validate_move_sets = validate_uniform_move_sets


@contextmanager
def use_mixed_training_states():
    """Replace only this process's training sampler and restore it on exit."""
    import permutation_puzzles.value_iteration as training

    original = training.scramble
    training.scramble = mixed_training_states
    try:
        yield
    finally:
        training.scramble = original
