"""Fourier composition attention, with optional persistent pair states."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from permutation_puzzles.walk_moments import return_moments


def unique_move_mask(perms, mask):
    """Retain the first real occurrence; padding and repeated actions do not count."""
    m = perms.shape[1]
    same = (perms[:, :, None, :] == perms[:, None, :, :]).all(-1)
    earlier = (
        torch.arange(m, device=perms.device)[None, :]
        < torch.arange(m, device=perms.device)[:, None]
    )
    return mask & ~(same & earlier & mask[:, None, :]).any(-1)


def cycle_lengths(perms):
    n = perms.shape[-1]
    identity = torch.arange(n, device=perms.device).expand_as(perms)
    cursor, lengths = identity, torch.zeros_like(perms)
    for k in range(1, n + 1):
        cursor = perms.gather(-1, cursor)
        lengths = torch.where((lengths == 0) & (cursor == identity), k, lengths)
    return lengths


def permutation_sign(perms):
    """Exact inversion parity; used on states, not on every composition word."""
    n = perms.shape[-1]
    upper = (
        torch.arange(n, device=perms.device)[:, None]
        < torch.arange(n, device=perms.device)[None, :]
    )
    inversions = ((perms.unsqueeze(-1) > perms.unsqueeze(-2)) & upper).sum((-1, -2))
    return (1 - 2 * (inversions % 2)).float()


def characters(perms, sign):
    """Normalized characters (n-1,1), (n-2,2), (n-2,1,1), and sign, n >= 4."""
    n = perms.shape[-1]
    assert n >= 4
    identity = torch.arange(n, device=perms.device)
    c1 = (perms == identity).sum(-1).float()
    c2 = ((perms.gather(-1, perms) == identity).sum(-1).float() - c1) / 2
    return torch.stack(
        (
            (c1 - 1) / (n - 1),
            (c1 * (c1 - 3) / 2 + c2) / (n * (n - 3) / 2),
            ((c1 - 1) * (c1 - 2) / 2 - c2) / ((n - 1) * (n - 2) / 2),
            sign,
        ),
        -1,
    )


@torch.no_grad()
def composition_inputs(states, perms, mask):
    """Exact short-word features, plus float32 six-scale composition moments."""
    b, m, n = perms.shape
    mask = unique_move_mask(perms, mask)
    lengths = cycle_lengths(perms)
    move_sign = 1 - 2 * ((n - lengths.float().reciprocal().sum(-1).round().long()) % 2)
    state_sign = permutation_sign(states)
    state = characters(states, state_sign)
    move = characters(perms, move_sign.float())
    sg = states[:, None, :].expand(b, m, n).gather(-1, perms)
    state_move = characters(sg, state_sign[:, None] * move_sign)
    # Row g, column h: g[h], then s[g[h]]. The transpose supplies s[h[g]].
    gh = (
        perms[:, :, None, :]
        .expand(b, m, m, n)
        .gather(-1, perms[:, None, :, :].expand(b, m, m, n))
    )
    pair_sign = move_sign[:, :, None] * move_sign[:, None, :]
    gh_features = characters(gh, pair_sign.float())
    sgh = states[:, None, None, :].expand_as(gh).gather(-1, gh)
    state_pair = characters(sgh, state_sign[:, None, None] * pair_sign)
    inverse_g = perms.argsort(-1)
    relative = (
        inverse_g[:, :, None, :]
        .expand_as(gh)
        .gather(-1, perms[:, None, :, :].expand_as(gh))
    )
    relations = torch.cat(
        (
            gh_features,
            characters(relative, pair_sign.float()),
            state_pair,
            state_pair.transpose(1, 2),
        ),
        -1,
    )
    # Fixed analytical features should not inherit the target network's bf16 autocast.
    with torch.autocast(device_type=states.device.type, enabled=False):
        moments = return_moments(states, perms, mask)
    metadata = torch.stack(
        (torch.full_like(state_sign, math.log(n)), mask.sum(-1).float().log()), -1
    )
    global_features = torch.cat((state, moments, n * moments - 1, metadata), -1)
    return {
        "mask": mask,
        "lengths": lengths,
        "state": state,
        "move": move,
        "state_move": state_move,
        "relations": relations,
        "global": global_features,
    }


class MoveAttention(nn.Module):
    def __init__(self, width, heads, relation_width):
        super().__init__()
        assert width % heads == 0
        self.heads, self.head_dim = heads, width // heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.bias = nn.Linear(relation_width, heads)
        self.relation_value = nn.Linear(relation_width, width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.Linear(width, 2 * width), nn.ReLU(), nn.Linear(2 * width, width)
        )

    def forward(self, tokens, relations, mask):
        b, m, d = tokens.shape
        q, k, v = (
            self.qkv(self.norm1(tokens))
            .view(b, m, 3, self.heads, self.head_dim)
            .unbind(2)
        )
        scores = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(self.head_dim)
        scores = scores + self.bias(relations).permute(0, 3, 1, 2)
        weights = scores.masked_fill(~mask[:, None, None, :], -torch.inf).softmax(-1)
        values = torch.einsum("bhij,bjhd->bihd", weights, v)
        # Linearity permits aggregate-then-project, avoiding B*M*M*width values.
        edge_mean = torch.einsum("bhij,bijp->bihp", weights, relations)
        edge_value = torch.einsum(
            "bihp,hdp->bihd",
            edge_mean,
            self.relation_value.weight.view(self.heads, self.head_dim, -1),
        )
        edge_value = edge_value + self.relation_value.bias.view(
            self.heads, self.head_dim
        )
        tokens = tokens + self.out((values + edge_value).reshape(b, m, d))
        tokens = tokens + self.ff(self.norm2(tokens))
        return tokens * mask.unsqueeze(-1)


def pair_mlp(inputs, hidden, outputs):
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, outputs)
    )


class PairComposition(nn.Module):
    def __init__(self, width, channels):
        super().__init__()
        self.forward_edge, self.backward_edge = (
            nn.Linear(width, channels),
            nn.Linear(width, channels),
        )
        self.norm = nn.LayerNorm(channels)
        self.left = pair_mlp(channels, 2 * channels, channels)
        self.right = pair_mlp(channels, 2 * channels, channels)
        self.update = pair_mlp(4 * channels, 2 * channels, channels)
        self.read_norm = nn.LayerNorm(channels)
        self.read = pair_mlp(channels, 2 * channels, channels)
        self.to_move = nn.Linear(channels, width)

    def forward(self, pairs, tokens, onto, perms, mask):
        n = pairs.shape[1]
        normalized = self.norm(pairs)
        left = self.left(normalized).permute(0, 3, 1, 2)
        right = self.right(normalized).permute(0, 3, 1, 2)
        composed = (left @ right).permute(0, 2, 3, 1) / n
        written = torch.einsum(
            "bgpq,bgc->bpqc", onto, self.forward_edge(tokens)
        ) + torch.einsum("bgqp,bgc->bpqc", onto, self.backward_edge(tokens))
        pairs = pairs + self.update(
            torch.cat((normalized, normalized.transpose(1, 2), composed, written), -1)
        )
        # phi is computed once per position pair, then each move gathers its edges.
        readable = self.read(self.read_norm(pairs))
        b, m = mask.shape
        selected = (
            readable[:, None]
            .expand(-1, m, -1, -1, -1)
            .gather(
                3, perms[:, :, :, None, None].expand(b, m, n, 1, readable.shape[-1])
            )
            .squeeze(3)
        )
        tokens = (tokens + self.to_move(selected.mean(2))) * mask.unsqueeze(-1)
        return pairs, tokens


class FourierPairNet(nn.Module):
    def __init__(
        self,
        width=160,
        layers=4,
        heads=4,
        pair_channels=32,
        relation_width=32,
        pair_branch=True,
    ):
        super().__init__()
        self.pair_branch = pair_branch
        self.cycle_encoder = pair_mlp(3, 32, 32)
        self.move_encoder = pair_mlp(47, width, width)
        self.relation_encoder = pair_mlp(16, relation_width, relation_width)
        self.attention = nn.ModuleList(
            MoveAttention(width, heads, relation_width) for _ in range(layers)
        )
        self.pair_blocks = (
            nn.ModuleList(PairComposition(width, pair_channels) for _ in range(layers))
            if pair_branch
            else None
        )
        self.pair_embedding = nn.Embedding(8, pair_channels) if pair_branch else None
        self.readout = nn.Sequential(
            nn.Linear(2 * width + 18 + (3 * pair_channels if pair_branch else 0), 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, states, perms, mask):
        features = composition_inputs(states, perms, mask)
        mask = features["mask"]
        b, m, n = perms.shape
        lengths = features["lengths"].float()
        cycle_input = torch.stack(
            (lengths.log(), lengths.reciprocal(), lengths / n), -1
        )
        cycle_summary = (self.cycle_encoder(cycle_input) / lengths.unsqueeze(-1)).sum(
            -2
        ) / 4
        support = (
            (perms != torch.arange(n, device=perms.device))
            .float()
            .mean(-1, keepdim=True)
        )
        token_input = torch.cat(
            (
                features["move"],
                features["state_move"],
                features["state"][:, None].expand(-1, m, -1),
                cycle_summary,
                support,
                features["global"][:, None, -2:].expand(-1, m, -1),
            ),
            -1,
        )
        tokens = self.move_encoder(token_input) * mask.unsqueeze(-1)
        relations = self.relation_encoder(features["relations"])
        if self.pair_branch:
            ar = torch.arange(n, device=states.device)
            belongs = states.unsqueeze(-1) == ar
            diagonal = (ar[:, None] == ar[None, :]).expand(b, n, n)
            pairs = self.pair_embedding(
                4 * diagonal.long()
                + 2 * belongs.long()
                + belongs.transpose(1, 2).long()
            )
            onto = (perms.unsqueeze(-1) == ar).float() * mask[:, :, None, None]
        for i, layer in enumerate(self.attention):
            if self.pair_branch:
                pairs, tokens = self.pair_blocks[i](pairs, tokens, onto, perms, mask)
            tokens = layer(tokens, relations, mask)
        mean = tokens.sum(1) / mask.sum(1, keepdim=True)
        maximum = tokens.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(1)
        pooled = [mean, maximum, features["global"]]
        if self.pair_branch:
            pooled.extend(
                (
                    pairs.mean((1, 2)),
                    pairs.diagonal(dim1=1, dim2=2).mean(-1),
                    pairs.amax((1, 2)),
                )
            )
        value = F.softplus(self.readout(torch.cat(pooled, -1)).squeeze(-1))
        solved = (states == torch.arange(n, device=states.device)).all(-1)
        return torch.where(solved, torch.zeros_like(value), value)
