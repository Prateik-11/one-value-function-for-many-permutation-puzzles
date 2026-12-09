"""No-label moment-matching control for the learned Fourier readout.

The score is a Gaussian matched-filter approximation, not a true likelihood.
Uniform-state feature covariance is known exactly; higher moments are not Gaussian.
"""

import torch
from torch import nn

from permutation_puzzles.return_traces import FEATURE_CONFIG

FILTER = {
    "max_power": FEATURE_CONFIG["max_power"],
    "prior": "uniform over powers and uniform-state component",
    "tail_distance": FEATURE_CONFIG["max_power"] + 1,
    "fit_parameters": 0,
}


def matched_scores(features, n, max_power=FILTER["max_power"]):
    dimensions = torch.tensor(
        [n - 1, n * (n - 3) // 2, (n - 1) * (n - 2) // 2],
        dtype=features.dtype,
        device=features.device,
    )
    z = features[:, : 3 * max_power].reshape(-1, 3, max_power).sinh()
    logs = features[:, 3 * max_power : 6 * max_power].reshape(-1, 3, max_power)
    active = features[:, 6 * max_power : 9 * max_power].reshape(-1, 3, max_power)
    mean = dimensions.sqrt()[None, :, None] * logs.exp() * active
    return (mean * z - 0.5 * mean.square()).sum(1)


def matched_value(features, n, max_power=FILTER["max_power"]):
    scores = matched_scores(features, n, max_power)
    scores = torch.cat([scores, torch.zeros_like(scores[:, :1])], dim=1)
    distances = torch.arange(
        1, max_power + 2, dtype=features.dtype, device=features.device
    )
    return (scores.softmax(1) * distances[None]).sum(1)


class FourierFilter(nn.Module):
    def __init__(self, prepared):
        super().__init__()
        self.prepared = prepared

    def forward(self, states, perms, mask):
        return matched_value(self.prepared(states, perms, mask), states.shape[1])
