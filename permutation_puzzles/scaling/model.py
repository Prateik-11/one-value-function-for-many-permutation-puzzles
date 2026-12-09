"""Deepen each existing shared MLP without changing widths or set pooling."""

import math
import torch
from torch import nn
from permutation_puzzles.objectives import FourierValueNet
from permutation_puzzles.scaling.config import ARMS, RECIPE


from permutation_puzzles.depth import ResidualBlock, DeepMLP


class DepthNet(FourierValueNet):
    def __init__(self, arm):
        spec = ARMS[arm]
        super().__init__(16, {**RECIPE, "scale": spec["scale"]})
        self.arm = arm
        if spec["blocks"]:
            for name in ("phi1", "phi2", "tok", "out"):
                setattr(self, name, DeepMLP(getattr(self, name), spec["blocks"]))
