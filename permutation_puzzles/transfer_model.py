"""Context adapters and new readouts around an unchanged pretrained RelNet."""

import torch
from torch import nn

from permutation_puzzles.relnet import RelNet, cycle_type
from permutation_puzzles.transfer_config import CONFIG


class TransferNet(nn.Module):
    def __init__(self, task, arm, pretrained):
        super().__init__()
        assert task in CONFIG["tasks"] and arm in CONFIG["arms"]
        self.task = task
        self.backbone = RelNet(
            d=CONFIG["dim"],
            layers=CONFIG["layers"],
            heads=CONFIG["heads"],
            d_pair=CONFIG["pair_dim"],
        )
        # All new parameters are initialized before loading weights, preserving
        # paired initialization and minibatch RNG for every experimental arm.
        self.context = (
            nn.Linear(3, CONFIG["pair_dim"], bias=False) if task != "tokens" else None
        )
        inputs = 2 * CONFIG["dim"] + (task != "tokens")
        # Downstream move counts differ greatly from the source. Normalize the
        # pooled feature scale identically for pretrained and random backbones.
        self.head = nn.Sequential(
            nn.LayerNorm(inputs), nn.Linear(inputs, 256), nn.ReLU(), nn.Linear(256, 1)
        )
        if arm in ("finetune", "pretrained_frozen"):
            self.backbone.load_state_dict(pretrained, strict=True)
        # The source distance readout is not a downstream trainable parameter.
        self.backbone.readout.requires_grad_(False)
        if arm in ("random_frozen", "pretrained_frozen"):
            self.backbone.requires_grad_(False)

    def encode(self, states, perms, mask, a, b, move_features=None):
        net = self.backbone
        batch, n = states.shape
        ar = torch.arange(n, device=states.device)
        h = net.home((states == ar).long())
        m = net.move_in(
            cycle_type(perms) if move_features is None else move_features
        ) * mask.unsqueeze(-1)
        eye = (ar[:, None] == ar[None, :]).expand(batch, n, n)
        belongs = states.unsqueeze(-1) == ar
        base = net.pair_in(
            eye.long() * 4 + belongs.long() * 2 + belongs.transpose(1, 2).long()
        )
        objective = torch.zeros(batch, device=states.device)
        if self.context is not None:
            assigned = b[
                torch.arange(batch, device=states.device)[:, None, None],
                states[:, :, None],
                states[:, None, :],
            ]
            context = torch.stack([a, assigned, a * assigned], -1)
            base = base + self.context(context)
            if self.task == "tsp":
                objective = (a * assigned).sum((1, 2)) / (2 * n)
            else:
                objective = (a * assigned).mean((1, 2))
        onto = (perms.unsqueeze(-1) == ar).float() * mask[:, :, None, None]
        for layer in net.layers:
            h, m = layer(h, m, layer.pairs(base, m, onto), perms, mask)
        mm = (m * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        pooled = torch.cat([h.mean(1), mm], -1)
        return pooled, objective

    def forward(self, states, perms, mask, a, b, move_features=None):
        pooled, objective = self.encode(states, perms, mask, a, b, move_features)
        if self.context is not None:
            pooled = torch.cat([pooled, objective[:, None]], -1)
        return self.head(pooled).squeeze(-1) + objective
