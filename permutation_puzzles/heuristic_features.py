"""Prepared tensor queries for the training-free Fourier heuristic."""

import numpy as np
import torch
from torch import nn

from permutation_puzzles.return_traces import FEATURE_CONFIG, FourierContext, KINDS


class ContextGroup(nn.Module):
    def __init__(self, puzzles, max_power):
        super().__init__()
        contexts = [FourierContext(p, max_power=max_power) for p in puzzles]
        self.costs = [c.cost for c in contexts]
        self.register_buffer(
            "perms", torch.tensor(np.array(puzzles), dtype=torch.long), persistent=False
        )
        self.max_power = max_power
        self.dimensions = [b.dimension for b in contexts[0].blocks]
        for j in range(len(KINDS)):
            self.register_buffer(
                f"matrices_{j}",
                torch.tensor(
                    np.stack([c.blocks[j].matrices for c in contexts]),
                    dtype=torch.float32,
                ),
                persistent=False,
            )
        metadata = []
        for c in contexts:
            logs = np.maximum(np.concatenate([b.log_norm for b in c.blocks]), -80.0)
            active = np.concatenate([b.active for b in c.blocks])
            metadata.append(np.concatenate([logs, active, [np.log(c.n), np.log(c.k)]]))
        self.register_buffer(
            "metadata",
            torch.tensor(np.stack(metadata), dtype=torch.float32),
            persistent=False,
        )
        i, j = np.where(~np.eye(contexts[0].n, dtype=bool))
        self.register_buffer("left", torch.tensor(i), persistent=False)
        self.register_buffer("right", torch.tensor(j), persistent=False)

    def forward(self, states, index):
        n = states.shape[1]
        left, right = states[:, self.left], states[:, self.right]
        pair_target = left * (n - 1) + right - (right > left).long()
        values = []
        power = torch.arange(self.max_power, device=states.device)
        for j, dimension in enumerate(self.dimensions):
            target = states if j == 0 else pair_target
            source = torch.arange(target.shape[1], device=states.device)
            matrix = getattr(self, f"matrices_{j}")
            trace = matrix[
                index[:, None, None],
                power[None, :, None],
                target[:, None],
                source[None, None],
            ].sum(-1)
            values.append((dimension**0.5 * trace).asinh())
        return torch.cat(values + [self.metadata[index]], dim=1)


class PreparedFourierFeatures(nn.Module):
    def __init__(self, puzzles, max_power=FEATURE_CONFIG["max_power"]):
        super().__init__()
        groups, seen = {}, set()
        for puzzle in puzzles:
            p = np.asarray(puzzle, dtype=np.int64)
            k, n = p.shape
            signature = (n, tuple(sorted(map(tuple, p))))
            assert signature not in seen, "Duplicate prepared move set"
            seen.add(signature)
            groups.setdefault(f"n{n}_k{k}", []).append(p)
        self.groups = nn.ModuleDict(
            {key: ContextGroup(ps, max_power) for key, ps in groups.items()}
        )
        self.preprocessing = [row for g in self.groups.values() for row in g.costs]

    def forward(self, states, perms, mask):
        batch, n = states.shape
        counts = mask.sum(1)
        k = int(counts[0])
        assert bool((counts == k).all()), "Group calls by number of valid generators"
        group = self.groups[f"n{n}_k{k}"]
        real = perms[mask].reshape(batch, k, n)
        eq = (real[:, None, :, None] == group.perms[None, :, None]).all(-1)
        match = (eq.sum(-1) == 1).all(-1) & (eq.sum(-2) == 1).all(-1)
        assert bool((match.sum(1) == 1).all()), (
            "Every puzzle must be prepared exactly once"
        )
        return group(states, match.long().argmax(1))
