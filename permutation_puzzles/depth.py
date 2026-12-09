import math
import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, width, blocks):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.first = nn.Linear(width, width)
        self.last = nn.Linear(width, width)
        self.scale = 1 / math.sqrt(blocks)
        # Identity initialization retains the exact shallow initial function.
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, x):
        return x + self.scale * self.last(torch.relu(self.first(self.norm(x))))


class DeepMLP(nn.Module):
    def __init__(self, original, blocks):
        super().__init__()
        assert len(original) == 3 and isinstance(original[1], nn.ReLU)
        self.first, self.activation, self.last = original
        self.blocks = nn.Sequential(
            *(ResidualBlock(self.first.out_features, blocks) for _ in range(blocks))
        )

    def forward(self, x):
        return self.last(self.blocks(self.activation(self.first(x))))
