"""Prepared one- and two-piece pattern databases for directed permutation puzzles.

This is a classical abstraction baseline, not a learned model. Preprocessing uses
only the supplied generators, never full-puzzle distances or evaluation states.
"""

import time

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from torch import nn

from permutation_puzzles.io import digest


def pair_index(i, j, n):
    return i * (n - 1) + j - (j > i).astype(np.int64)


def abstract_distances(perms):
    start = time.monotonic()
    p = np.asarray(perms, dtype=np.int64)
    k, n = p.shape
    assert n >= 2 and k > 0
    assert np.array_equal(np.sort(p, axis=1), np.tile(np.arange(n), (k, 1)))
    assert len({tuple(row) for row in p}) == k
    inverse = np.argsort(p, axis=1)  # the piece at i moves to inverse[g, i]
    i, j = np.where(~np.eye(n, dtype=bool))
    next_pair = pair_index(inverse[:, i], inverse[:, j], n)

    def distances(next_state):
        vertices = next_state.shape[1]
        graph = csr_matrix(
            (
                np.ones(next_state.size),
                (np.tile(np.arange(vertices), k), next_state.ravel()),
            ),
            shape=(vertices, vertices),
        )
        d = shortest_path(graph, directed=True, unweighted=True, method="D")
        assert np.isfinite(d).all(), "Abstract graph must be strongly connected"
        assert d.max() <= np.iinfo(np.int16).max
        return d.astype(np.int16)

    single, pair = distances(inverse), distances(next_pair)
    support = int((p != np.arange(n)).sum(1).max())
    assert support > 0
    return (
        single,
        pair,
        support,
        {
            "n": n,
            "k": k,
            "puzzle_id": digest(sorted(p.tolist())),
            "single_vertices": n,
            "pair_vertices": n * (n - 1),
            "directed_edge_proposals": k * n * n,
            "distance_entries": int(single.size + pair.size),
            "distance_bytes": int(single.nbytes + pair.nbytes),
            "seconds": time.monotonic() - start,
        },
    )


class PatternGroup(nn.Module):
    def __init__(self, puzzles):
        super().__init__()
        records = [abstract_distances(p) for p in puzzles]
        self.costs = [row[3] for row in records]
        self.register_buffer("perms", torch.tensor(np.array(puzzles), dtype=torch.long))
        self.register_buffer("single", torch.tensor(np.stack([r[0] for r in records])))
        self.register_buffer("pair", torch.tensor(np.stack([r[1] for r in records])))
        self.register_buffer("support", torch.tensor([r[2] for r in records]))
        n = self.perms.shape[-1]
        i, j = np.triu_indices(n, k=1)
        self.register_buffer("left", torch.tensor(i))
        self.register_buffer("right", torch.tensor(j))
        self.register_buffer("source", torch.tensor(pair_index(i, j, n)))


class PairDistance(nn.Module):
    """Admissible, consistent maximum and support-normalized sum of pattern distances.

    The call contract is a batch with one n and one number of valid moves. Batches
    may contain several prepared puzzles; move order and masked padding are ignored.
    Unprepared puzzles fail instead of triggering unaccounted preprocessing.
    """

    def __init__(self, puzzles):
        super().__init__()
        groups = {}
        signatures = set()
        for perms in puzzles:
            p = np.asarray(perms, dtype=np.int64)
            k, n = p.shape
            signature = (n, tuple(sorted(map(tuple, p))))
            assert signature not in signatures, "Duplicate prepared move set"
            signatures.add(signature)
            groups.setdefault(f"n{n}_k{k}", []).append(p)
        self.groups = nn.ModuleDict(
            {key: PatternGroup(ps) for key, ps in groups.items()}
        )
        self.preprocessing = [
            cost for group in self.groups.values() for cost in group.costs
        ]

    def forward(self, states, perms, mask):
        batch, n = states.shape
        counts = mask.sum(1)
        k = int(counts[0])
        assert bool((counts == k).all()), "Group calls by number of valid generators"
        group = self.groups[f"n{n}_k{k}"]
        real = perms[mask].reshape(batch, k, n)
        # Exact, order-independent set match; no hash-collision assumption.
        eq = (real[:, None, :, None, :] == group.perms[None, :, None, :, :]).all(-1)
        match = (eq.sum(-1) == 1).all(-1) & (eq.sum(-2) == 1).all(-1)
        assert bool((match.sum(1) == 1).all()), (
            "Every puzzle must be prepared exactly once"
        )
        index = match.long().argmax(1)
        left, right = states[:, group.left], states[:, group.right]
        target = left * (n - 1) + right - (right > left).long()
        pair = group.pair[index[:, None], group.source[None], target].long()
        single = group.single[
            index[:, None], torch.arange(n, device=states.device), states
        ].long()
        support = group.support[index]
        affected_pairs = n * (n - 1) // 2 - (n - support) * (n - support - 1) // 2
        single_bound = torch.maximum(
            single.max(1).values, (single.sum(1) + support - 1) // support
        )
        pair_bound = torch.maximum(
            pair.max(1).values, (pair.sum(1) + affected_pairs - 1) // affected_pairs
        )
        return torch.maximum(single_bound, pair_bound).float()
