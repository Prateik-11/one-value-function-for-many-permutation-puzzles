"""Exact distance tables for many move sets at once, on the GPU.

For n = 8 a table is one int8 per state (40,320 per move set), indexed by Lehmer rank, so
20,000 move sets take ~0.8 GB. Used for diagnosis only (supervised "exact" targets and
filtering); value iteration never reads them.
"""

from __future__ import annotations

from math import factorial

import numpy as np
import torch

from permutation_puzzles.permutations import unrank

FAR = 127  # "not reached yet"


def rank_t(s: torch.Tensor) -> torch.Tensor:
    """Lehmer rank, (..., n) long -> (...) long. Matches permutation_puzzles.permutations.rank."""
    n = s.shape[-1]
    r = torch.zeros(s.shape[:-1], dtype=torch.long, device=s.device)
    for i in range(n - 1):
        r = r * (n - i) + (s[..., i + 1 :] < s[..., i : i + 1]).sum(-1)
    return r


@torch.no_grad()
def distance_tables(
    perms: torch.Tensor, mask: torch.Tensor, chunk: int = 32
) -> torch.Tensor:
    """perms (P, M, n) padded with identity, mask (P, M) -> (P, n!) int8 exact distance to solved
    (-1 if unreachable). Bellman iteration d(s) = 1 + min over real moves g of d(s o g), d(e) = 0."""
    P, M, n = perms.shape
    N = factorial(n)
    dev = perms.device
    states = torch.as_tensor(
        unrank(np.arange(N), n), device=dev
    )  # (N, n); rank of identity is 0
    out = torch.empty((P, N), dtype=torch.int8, device=dev)
    for i in range(0, P, chunk):
        p, mk = perms[i : i + chunk], mask[i : i + chunk]
        c = len(p)
        nxt = (
            states[None, None]
            .expand(c, M, N, n)
            .gather(3, p[:, :, None, :].expand(c, M, N, n))
        )
        succ = rank_t(nxt).view(c, M * N)  # rank of s o g for every state s and move g
        del nxt
        d = torch.full((c, N), FAR, dtype=torch.int16, device=dev)
        d[:, 0] = 0
        while True:
            nb = d.gather(1, succ).view(c, M, N).masked_fill(~mk[:, :, None], FAR)
            new = torch.minimum(d, (nb.min(1).values + 1).clamp(max=FAR))
            if torch.equal(new, d):
                break
            d = new
        out[i : i + c] = torch.where(d >= FAR, torch.full_like(d, -1), d).to(torch.int8)
    return out
