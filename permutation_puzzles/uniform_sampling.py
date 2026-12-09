"""Uniform training states for paired comparisons with the scramble baseline.

Keep the baseline's explicit generator at exactly the same position, so each step
selects the same move sets in both runs. Uniform states use the separate global
Torch RNG, already saved/restored by TrainingCheckpoint. No puzzle moves are
applied to generate these states.
"""

from contextlib import contextmanager
from math import factorial

import numpy as np
import torch


def validate_uniform_move_sets(sets, n, log=print):
    """Require every permutation to be solvable before using full-S_n sampling.

    This is an exact group-order check of the actual training pool, including
    cached or externally supplied pools. A proper subgroup needs a different
    sampler that is uniform over that reachable subgroup; it must not use the
    unrestricted Fisher-Yates sampler below. Python factorial avoids overflow.
    """
    from sympy.combinatorics import Permutation, PermutationGroup

    if n < 1 or not sets:
        raise ValueError(
            "Uniform training requires a positive permutation size and a nonempty move-set pool"
        )
    expected_order = factorial(n)
    checked = set()
    log(f"Checking full-state reachability for {len(sets)} uniform-training move sets")
    for index, item in enumerate(sets):
        perms = np.asarray(item["perms"])
        if (
            perms.ndim != 2
            or perms.shape[0] == 0
            or perms.shape[1] != n
            or perms.dtype.kind not in "iu"
            or not np.array_equal(
                np.sort(perms, axis=1), np.broadcast_to(np.arange(n), perms.shape)
            )
        ):
            raise ValueError(
                f"Training move set {index} must contain permutations of 0..{n - 1}"
            )
        signature = tuple(sorted(set(map(tuple, perms.tolist()))))
        if signature not in checked:
            order = int(
                PermutationGroup([Permutation(list(p)) for p in signature]).order()
            )
            if order != expected_order:
                raise ValueError(
                    f"Uniform training would include unsolvable states: move set {index} reaches "
                    f"{order} of {expected_order} permutations (does not generate S_{n}). "
                    "Use a move set generating S_n or a sampler uniform over its reachable subgroup."
                )
            checked.add(signature)
        if (index + 1) % 1000 == 0:
            log(f"Reachability checked: {index + 1}/{len(sets)} move sets")
    log(
        f"Reachability verified: all {len(sets)} move sets generate S_{n} ({len(checked)} unique)"
    )


def uniform_permutations(batch: int, n: int, device, generator=None) -> torch.Tensor:
    """Unrestricted Fisher-Yates utility; training requires validate_uniform_move_sets first."""
    states = torch.arange(n, device=device).expand(batch, n).clone()
    rows = torch.arange(batch, device=device)
    for end in range(n - 1, 0, -1):
        positions = torch.randint(end + 1, (batch,), device=device, generator=generator)
        chosen, last = states[rows, positions], states[:, end].clone()
        states[rows, positions] = last
        states[:, end] = chosen
    return states


def uniform_training_states(perms, mask, lengths, gen):
    """Replacement for train.scramble with the same signature and RNG accounting.

    Discard the baseline's move-index draws to keep its future move-set selections
    paired. lengths controls only this accounting, never the uniform state sample.
    The global Torch RNG is independent of gen and included in existing checkpoints.
    """
    for _ in range(int(lengths.max())):
        torch.multinomial(mask.float(), 1, generator=gen)
    return uniform_permutations(len(perms), perms.shape[-1], perms.device)


uniform_training_states.validate_move_sets = validate_uniform_move_sets


@contextmanager
def use_uniform_training_states():
    """Change only this process's training sampler; restore it on leaving the run.

    The validator accompanies the sampler, so train() checks the full move-set
    pool before any optimization. Evaluation
    generates its states independently and is unaffected.
    """
    import permutation_puzzles.value_iteration as training

    original = training.scramble
    training.scramble = uniform_training_states
    try:
        yield
    finally:
        training.scramble = original
