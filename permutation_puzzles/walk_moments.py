"""A small invariant composition feature addition to the existing RelNet.

Random-walk return moments are established graph features. This module is a
mechanistic ablation, not a claim of a new general graph-network architecture.
"""

import math

import torch
from torch import nn

from permutation_puzzles.relnet import RelNet

POWERS = (1, 2, 3, 4, 8, 16)


def return_moments(states, perms, mask, powers=POWERS):
    """Expected fraction of pieces at home after each specified number of moves.

    A[p,q] is the probability a random generator maps p to q. Since s'[p]=s[g[p]],
    E[home fraction after l moves] = trace(S A**l)/n, where S[p,q]=1{s[p]=q}.
    All position renamings act by simultaneous conjugation, leaving traces fixed.
    """
    n = states.shape[1]
    ar = torch.arange(n, device=states.device)
    adjacency = ((perms.unsqueeze(-1) == ar) & mask[:, :, None, None]).float().sum(1)
    adjacency = adjacency / mask.sum(1)[:, None, None]
    state_matrix = (states.unsqueeze(-1) == ar).float()
    power = torch.eye(n, device=states.device).expand(len(states), -1, -1)
    columns = []
    for depth in range(1, max(powers) + 1):
        power = power @ adjacency
        if depth in powers:
            columns.append((state_matrix * power.transpose(1, 2)).sum((1, 2)) / n)
    return torch.stack(columns, dim=1)


class MomentRelNet(RelNet):
    """RelNet plus a small value correction from composition-sensitive invariants."""

    def __init__(self, d=128, layers=4, heads=4, d_pair=32, moment_width=32):
        super().__init__(d, layers, heads, d_pair)
        self.moment_readout = nn.Sequential(
            nn.Linear(2 * len(POWERS) + 2, moment_width),
            nn.ReLU(),
            nn.Linear(moment_width, 1),
        )
        # Starts at exactly the base prediction, allowing a controlled warm start.
        nn.init.zeros_(self.moment_readout[-1].weight)
        nn.init.zeros_(self.moment_readout[-1].bias)

    def forward(self, states, perms, mask):
        base = super().forward(states, perms, mask)
        n = states.shape[1]
        moments = return_moments(states, perms, mask)
        features = torch.cat(
            [
                moments,
                n * moments - 1,
                torch.full_like(base[:, None], math.log(n)),
                mask.sum(1, keepdim=True).float().log(),
            ],
            dim=1,
        )
        return base + self.moment_readout(features).squeeze(-1)
