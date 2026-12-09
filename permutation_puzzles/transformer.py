"""Plain bidirectional value Transformer for fixed-size permutation puzzles.

State tokens contain piece IDs; their positions enter attention through RoPE.
Each move is one token made from its flattened permutation matrix. All moves
share RoPE position zero, so their ordering cannot affect the value readout.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        # Accumulate low-precision reductions in fp32; retain fp64 in tests.
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        normalized = work * torch.rsqrt(work.square().mean(-1, keepdim=True) + self.eps)
        return (normalized * self.weight).to(x.dtype)


def apply_rope(x, cos, sin):
    """Rotate adjacent channel pairs; x is [batch, heads, tokens, head_dim]."""
    even, odd = x[..., 0::2], x[..., 1::2]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, intermediate):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.attn_norm, self.ff_norm = RMSNorm(dim), RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        self.out = nn.Linear(dim, dim, bias=False)
        self.gate_up = nn.Linear(dim, 2 * intermediate, bias=False)
        self.down = nn.Linear(intermediate, dim, bias=False)

    def forward(self, x, keep_keys, cos, sin):
        batch, tokens, dim = x.shape
        q, k, v = (
            self.qkv(self.attn_norm(x))
            .view(batch, tokens, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=keep_keys, dropout_p=0.0, is_causal=False
        )
        x = x + self.out(y.transpose(1, 2).reshape(batch, tokens, dim))
        gate, up = self.gate_up(self.ff_norm(x)).chunk(2, -1)
        return x + self.down(F.silu(gate) * up)


class PermutationTransformer(nn.Module):
    def __init__(
        self,
        n=16,
        dim=128,
        layers=4,
        heads=4,
        intermediate=384,
        move_hidden=256,
        rope_base=10000.0,
    ):
        super().__init__()
        if n < 1 or layers < 1 or heads < 1 or dim % heads or (dim // heads) % 2:
            raise ValueError(
                "Require positive n/layers/heads and an even integral head dimension"
            )
        self.n = n
        self.piece = nn.Embedding(n, dim)
        self.token_type = nn.Parameter(torch.empty(2, dim))
        self.value_token = nn.Parameter(torch.empty(1, 1, dim))
        self.move_encoder = nn.Sequential(
            nn.Linear(n * n, move_hidden), nn.SiLU(), nn.Linear(move_hidden, dim)
        )
        self.blocks = nn.ModuleList(
            TransformerBlock(dim, heads, intermediate) for _ in range(layers)
        )
        self.final_norm = RMSNorm(dim)
        self.readout = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 1))
        frequencies = rope_base ** (
            -torch.arange(0, dim // heads, 2).float() / (dim // heads)
        )
        self.register_buffer("rope_frequencies", frequencies, persistent=False)
        self.apply(self._initialize)
        nn.init.normal_(self.token_type, std=0.02)
        nn.init.normal_(self.value_token, std=0.02)
        for block in self.blocks:
            nn.init.normal_(block.out.weight, std=0.02 / math.sqrt(2 * layers))
            nn.init.normal_(block.down.weight, std=0.02 / math.sqrt(2 * layers))

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, states, perms, mask):
        batch, n = states.shape
        if (
            n != self.n
            or perms.ndim != 3
            or perms.shape[0] != batch
            or perms.shape[2] != n
            or mask.shape != perms.shape[:2]
            or mask.dtype != torch.bool
        ):
            raise ValueError(
                "Expected states [B,n], moves [B,M,n], and boolean mask [B,M]"
            )
        state_tokens = self.piece(states) + self.token_type[0]
        # Ignore padding before indexing, including out-of-range padding contents.
        safe_perms = perms.masked_fill(~mask[..., None], 0)
        matrices = F.one_hot(safe_perms, n).flatten(-2).to(state_tokens.dtype)
        move_tokens = self.move_encoder(matrices) + self.token_type[1]
        x = torch.cat(
            (self.value_token.expand(batch, -1, -1), state_tokens, move_tokens), 1
        )
        keep = torch.cat(
            (torch.ones(batch, n + 1, dtype=torch.bool, device=mask.device), mask), 1
        )
        positions = torch.cat(
            (
                torch.zeros(1, device=states.device),
                torch.arange(n, device=states.device),
                torch.zeros(perms.shape[1], device=states.device),
            )
        )
        angles = positions[:, None] * self.rope_frequencies
        cos, sin = angles.cos()[None, None], angles.sin()[None, None]
        for block in self.blocks:
            x = block(x, keep[:, None, None, :], cos, sin)
        return self.readout(self.final_norm(x[:, 0])).squeeze(-1)
