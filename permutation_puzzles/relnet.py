"""Relational value network V(s, Sigma): renaming positions cannot change its output, and nothing
in it depends on n.

Renaming positions by pi turns a puzzle (s, Sigma) into (pi s pi^-1, {pi g pi^-1}); the goal (the
identity) and every distance are unchanged. The MLP over one-hot(s) has to learn this from data.
Here it holds by construction:

  position tokens  h_p   start from one bit: is the piece at p already home (s[p] == p)?
  move tokens      m_g   start from the move's cycle type (support size, counts of 2..n-cycles),
                         which renaming does not change
  pair features    x_pq  for every ordered pair of positions: p == q, s[p] == q (the piece at p
                         belongs at q), s[q] == p, plus the sum over real moves g of embeddings of
                         m_g on the edges g[p] == q and g[q] == p (move g carries the piece at q
                         to p, or the piece at p to q)

Each layer: positions attend to positions, with attention logits and values shaped by x_pq;
then every move token reads the positions it connects (mean over p of [h_p, h_g(p)]); pair
features are rebuilt from the updated move tokens. Readout: MLP(mean_p h_p, mean_g m_g).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def cycle_type(perms: torch.Tensor, max_len: int = 10) -> torch.Tensor:
    """(..., n) permutations -> (..., max_len) features: fraction of moved positions, then the
    number of cycles of each length 2..max_len (divided by 4). Invariant under renaming."""
    n = perms.shape[-1]
    idx = torch.arange(n, device=perms.device).expand_as(perms)
    x, length = idx.clone(), torch.zeros_like(idx)
    for k in range(1, n + 1):  # cycle length of each position: first k with g^k(p) == p
        x = torch.gather(perms, -1, x)
        length = torch.where(
            (length == 0) & (x == idx), torch.full_like(length, k), length
        )
    feats = [(perms != idx).float().mean(-1, keepdim=True)]
    for k in range(2, max_len + 1):
        feats.append(((length == k).float().sum(-1, keepdim=True) / k) / 4)
    return torch.cat(feats, -1)


class RelLayer(nn.Module):
    def __init__(self, d: int, d_pair: int, heads: int):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.pair_bias = nn.Linear(d_pair, heads)
        self.pair_val = nn.Linear(d_pair, d)
        self.out = nn.Linear(d, d)
        self.ln1, self.ln2, self.ln_m = (
            nn.LayerNorm(d),
            nn.LayerNorm(d),
            nn.LayerNorm(d),
        )
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
        self.move_upd = nn.Sequential(
            nn.Linear(2 * d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d)
        )
        self.edge_fwd = nn.Linear(d, d_pair)
        self.edge_bwd = nn.Linear(d, d_pair)

    def pairs(
        self, base: torch.Tensor, m: torch.Tensor, onto: torch.Tensor
    ) -> torch.Tensor:
        """base (B,n,n,P); m (B,M,d); onto (B,M,n,n) float, onto[b,g,p,q] = 1 if g[p] == q (real moves)."""
        fwd = torch.einsum("bgpq,bge->bpqe", onto, self.edge_fwd(m))
        bwd = torch.einsum("bgqp,bge->bpqe", onto, self.edge_bwd(m))
        return base + fwd + bwd

    def forward(self, h, m, x, perms, mask):
        B, n, d = h.shape
        q, k, v = self.qkv(self.ln1(h)).view(B, n, 3, self.h, self.dk).unbind(2)
        logits = torch.einsum("bphk,bqhk->bhpq", q, k) / self.dk**0.5 + self.pair_bias(
            x
        ).permute(0, 3, 1, 2)
        a = logits.softmax(-1)
        vals = torch.einsum("bhpq,bqhk->bphk", a, v).reshape(B, n, d)
        vals = vals + torch.einsum(
            "bhpq,bpqhk->bphk", a, self.pair_val(x).view(B, n, n, self.h, self.dk)
        ).reshape(B, n, d)
        h = h + self.out(vals)
        h = h + self.ff(self.ln2(h))
        # each move reads the positions it connects
        hg = torch.gather(
            h.unsqueeze(1).expand(B, perms.shape[1], n, d),
            2,
            perms.unsqueeze(-1).expand(-1, -1, -1, d),
        )
        upd = self.move_upd(torch.cat([h.unsqueeze(1).expand_as(hg), hg], -1)).mean(2)
        m = m + upd * mask.unsqueeze(-1)
        return h, self.ln_m(m)


class RelNet(nn.Module):
    def __init__(self, d: int = 128, layers: int = 4, heads: int = 4, d_pair: int = 32):
        super().__init__()
        self.d_pair = d_pair
        self.home = nn.Embedding(2, d)
        self.move_in = nn.Sequential(nn.Linear(10, d), nn.ReLU(), nn.Linear(d, d))
        self.pair_in = nn.Embedding(8, d_pair)  # 3 bits: p == q, s[p] == q, s[q] == p
        self.layers = nn.ModuleList(RelLayer(d, d_pair, heads) for _ in range(layers))
        self.readout = nn.Sequential(
            nn.Linear(2 * d, 2 * d), nn.ReLU(), nn.Linear(2 * d, 1)
        )

    def forward(
        self, states: torch.Tensor, perms: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """states (B, n); perms (B, M, n); mask (B, M) -> V (B,)."""
        B, n = states.shape
        ar = torch.arange(n, device=states.device)
        h = self.home((states == ar).long())
        m = self.move_in(cycle_type(perms)) * mask.unsqueeze(-1)
        eye = (ar[:, None] == ar[None, :]).expand(B, n, n)
        belongs = states.unsqueeze(-1) == ar  # [b,p,q]: piece at p belongs at q
        base = self.pair_in(
            (eye.long() * 4 + belongs.long() * 2 + belongs.transpose(1, 2).long())
        )
        onto = (perms.unsqueeze(-1) == ar).float() * mask[:, :, None, None]  # (B,M,n,n)
        for layer in self.layers:
            x = layer.pairs(base, m, onto)
            h, m = layer(h, m, x, perms, mask)
        mm = (m * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.readout(torch.cat([h.mean(1), mm], -1)).squeeze(-1)


class LoopRelNet(RelNet):
    """Looped relational network: one block of `block` RelLayers, applied `loops` times with shared
    weights. The input tokens are added back at the start of every loop (so extra loops refine
    rather than drift), and a shared readout gives a value after every loop.
    Trained so that loop k is one Bellman backup of loop k-1 (permutation_puzzles.value_iteration: variant "looped").
    `self.loops` sets how many loops forward() runs; it can be raised at test time."""

    def __init__(
        self,
        d: int = 128,
        block: int = 2,
        heads: int = 4,
        d_pair: int = 32,
        loops: int = 4,
    ):
        super().__init__(d, block, heads, d_pair)
        self.loops = loops
        self.ln_h = nn.LayerNorm(d)
        self.ln_m = nn.LayerNorm(d)

    def forward(
        self, states, perms, mask, all_loops: bool = False, loops: int | None = None
    ):
        B, n = states.shape
        ar = torch.arange(n, device=states.device)
        h0 = self.home((states == ar).long())
        m0 = self.move_in(cycle_type(perms)) * mask.unsqueeze(-1)
        eye = (ar[:, None] == ar[None, :]).expand(B, n, n)
        belongs = states.unsqueeze(-1) == ar
        base = self.pair_in(
            (eye.long() * 4 + belongs.long() * 2 + belongs.transpose(1, 2).long())
        )
        onto = (perms.unsqueeze(-1) == ar).float() * mask[:, :, None, None]
        h, m, outs = h0, m0, []
        for _ in range(loops or self.loops):
            h, m = self.ln_h(h + h0), self.ln_m(m + m0) * mask.unsqueeze(-1)
            for layer in self.layers:
                x = layer.pairs(base, m, onto)
                h, m = layer(h, m, x, perms, mask)
            mm = (m * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(
                min=1
            )
            outs.append(self.readout(torch.cat([h.mean(1), mm], -1)).squeeze(-1))
        return torch.stack(outs, 1) if all_loops else outs[-1]
