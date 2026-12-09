"""Matched continuations with uniform or difficulty-balanced move-set sampling."""

import numpy as np
import torch
from .inverse_moves import inverse_closed
from .sampling import sample, walk, uniform_permutations


def hard_move_sets(raw):
    """Exact test: no nonidentity word of length one or two moves <=3 positions."""
    result = []
    for moves in raw:
        p = np.asarray(inverse_closed(moves))
        identity = np.arange(p.shape[-1])
        one = np.count_nonzero(p != identity, axis=-1)
        two = np.count_nonzero(p[:, p].reshape(-1, len(identity)) != identity, axis=-1)
        result.append(
            not (np.any((one > 0) & (one <= 3)) or np.any((two > 0) & (two <= 3)))
        )
    return result


class ContinuationSampler:
    def __init__(self, spec, raw, training_first=100):
        self.spec = spec
        if spec["sampling"] not in ("uniform", "hard_balanced"):
            raise ValueError(spec["sampling"])
        self.hard = self.easy = None
        if spec["sampling"] == "hard_balanced":
            labels = hard_move_sets(raw)
            self.hard = [i for i in range(training_first, len(raw)) if labels[i]]
            self.easy = [i for i in range(training_first, len(raw)) if not labels[i]]
            if not self.hard or not self.easy:
                raise ValueError(
                    "Difficulty-balanced training requires hard and easy move sets"
                )

    def __call__(self, p, m, diam, config, step, total, seed, batch):
        step += self.spec["source_updates"]
        if self.spec["sampling"] == "uniform":
            return sample(p, m, diam, config, step, total, seed, batch)
        if batch % 2:
            raise ValueError("The exact 50/50 mixtures require an even batch size")
        gen = torch.Generator(device=p.device).manual_seed(1000003 * seed + step + 1729)
        hard = torch.tensor(self.hard, device=p.device)
        easy = torch.tensor(self.easy, device=p.device)
        ids = torch.cat(
            [
                hard[
                    torch.randint(
                        len(hard), (batch // 2,), device=p.device, generator=gen
                    )
                ],
                easy[
                    torch.randint(
                        len(easy), (batch // 2,), device=p.device, generator=gen
                    )
                ],
            ]
        )
        ids = ids[torch.randperm(batch, device=p.device, generator=gen)]
        cap = (2 * diam[ids]).clamp(max=50)
        lengths = (torch.rand(batch, device=p.device, generator=gen) * (cap + 1)).long()
        states = walk(p[ids], m[ids], lengths, gen, False)
        uniform = torch.zeros(batch, device=p.device, dtype=torch.bool)
        uniform[torch.randperm(batch, device=p.device, generator=gen)[: batch // 2]] = (
            True
        )
        states[uniform] = uniform_permutations(batch // 2, p.shape[-1], p.device, gen)
        return states, ids, lengths, uniform, 1.0, gen
