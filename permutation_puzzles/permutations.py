"""Fast permutation utilities for n ~ 10: ranking and BFS over all n! states."""

from __future__ import annotations

from math import factorial

import numpy as np

# BFS stores one int8 distance per permutation, indexed by Lehmer rank (3.6 MB at n=10).
UNREACHED = -1


def rank(states: np.ndarray) -> np.ndarray:
    """Lehmer rank of each permutation: (B, n) -> (B,) in [0, n!)."""
    s = np.asarray(states)
    n = s.shape[1]
    r = np.zeros(len(s), dtype=np.int64)
    for i in range(n - 1):
        smaller_after = (s[:, i + 1 :] < s[:, i : i + 1]).sum(axis=1)
        r = r * (n - i) + smaller_after
    return r


def unrank(ranks: np.ndarray, n: int) -> np.ndarray:
    """Inverse of rank."""
    r = np.asarray(ranks, dtype=np.int64).copy()
    digits = np.zeros((len(r), n), dtype=np.int64)
    for i in range(n - 1, -1, -1):
        base = n - i
        digits[:, i] = r % base
        r //= base
    out = np.zeros((len(digits), n), dtype=np.int64)
    avail = np.tile(np.arange(n), (len(digits), 1))
    for i in range(n):
        d = digits[:, i]
        out[:, i] = avail[np.arange(len(d)), d]
        # remove the chosen element, keeping the rest in order
        mask = np.arange(avail.shape[1])[None, :] >= d[:, None]
        avail = np.where(mask[:, :-1], avail[:, 1:], avail[:, :-1])
    return out


def bfs(perms: np.ndarray, max_depth: int = 127) -> np.ndarray:
    """Exact distance to solved for every permutation, indexed by rank (-1 if unreachable).

    perms: (m, n) moves, applied as s' = s[perm]. We search outward from solved along
    inverse moves, so dist[rank(s)] is the fewest moves taking s to the identity.
    """
    perms = np.asarray(perms, dtype=np.int64)
    n = perms.shape[1]
    inv = np.argsort(perms, axis=1)
    dist = np.full(factorial(n), UNREACHED, dtype=np.int8)
    frontier = np.arange(n)[None, :]
    dist[rank(frontier)] = 0
    for depth in range(1, max_depth + 1):
        nxt = frontier[:, inv].reshape(-1, n)
        r = rank(nxt)
        r, first = np.unique(r, return_index=True)
        new = dist[r] == UNREACHED
        if not new.any():
            break
        dist[r[new]] = depth
        frontier = nxt[first[new]]
    return dist
