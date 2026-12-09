"""Random move sets for the multi-task experiment.

Every move set has 2..MAX_MOVES moves (permutations of n positions, none the identity).
About 80% are fully random permutations; the rest are random subsets of structured
families (flips, reversals, rotations, swaps, insertions) for coverage of "nice" moves.
A few well-known puzzles are always held out for testing (NAMED).

A move set is kept only if its moves can reach every one of the n! states, so every
scramble is solvable, and its hardest state is at most MAX_DIAMETER moves from solved
(checked by BFS in analyze()).
"""

from __future__ import annotations

import numpy as np

from permutation_puzzles.permutations import bfs, rank, unrank

MAX_MOVES = 10
MAX_DIAMETER = 25
STRUCTURED_FRACTION = 0.2


def _reverse(n, i, j):
    p = np.arange(n)
    p[i : j + 1] = p[i : j + 1][::-1]
    return p


def _rotate(n, k):
    return (np.arange(n) - k) % n


def _swap(n, i, j):
    p = np.arange(n)
    p[i], p[j] = p[j], p[i]
    return p


def _insert_top(n, k):
    p = np.arange(n)
    p[:k] = np.r_[np.arange(1, k), 0]
    return p


def family_moves(n: int) -> dict[str, list[np.ndarray]]:
    """Pools of structured moves; a structured move set is a random subset of one pool.
    (Pools that can never reach every state, like rotations alone, are mixed with reversals.)"""
    top = [_reverse(n, 0, k - 1) for k in range(2, n + 1)]
    bottom = [_reverse(n, n - k, n - 1) for k in range(2, n + 1)]
    segments = [_reverse(n, i, j) for i in range(n) for j in range(i + 1, n)]
    rotations = [_rotate(n, k) for k in range(1, n)]
    swaps = [_swap(n, i, j) for i in range(n) for j in range(i + 1, n)]
    inserts = [_insert_top(n, k) for k in range(2, n + 1)] + [
        np.argsort(_insert_top(n, k)) for k in range(2, n + 1)
    ]
    return {
        "top_flips": top,
        "bottom_flips": bottom,
        "top_and_bottom_flips": top + bottom,
        "segment_reversals": segments,
        "rotations_and_reversals": rotations + segments,
        "swaps": swaps,
        "insertions": inserts,
        "mixed": top + bottom + segments + rotations + swaps + inserts,
    }


def named_sets(n: int) -> dict[str, np.ndarray]:
    """Well-known puzzles, always in the test split."""
    return {
        "pancake": np.stack([_reverse(n, 0, k - 1) for k in range(2, n + 1)]),
        "bottom_flips": np.stack([_reverse(n, n - k, n - 1) for k in range(2, n + 1)]),
        "topspin_4": np.stack([_rotate(n, 1), _rotate(n, -1), _reverse(n, 0, 3)]),
        "insert_top": np.stack([_insert_top(n, k) for k in range(2, n + 1)]),
        "adjacent_swaps": np.stack([_swap(n, i, i + 1) for i in range(n - 1)]),
    }


def key(perms: np.ndarray) -> tuple:
    """Order-independent identity of a move set."""
    return tuple(sorted(map(tuple, np.asarray(perms).tolist())))


def generates_all(perms: np.ndarray) -> bool:
    """Do these moves reach all of S_n? (Cheap group check before running BFS.)"""
    from sympy.combinatorics import Permutation, PermutationGroup

    n = perms.shape[1]
    return PermutationGroup(
        [Permutation(list(map(int, p))) for p in perms]
    ).order() == np.prod(np.arange(1, n + 1))


def candidates(n: int, count: int, seed: int = 0) -> list[dict]:
    """`count` distinct move sets that reach every state (diameter not checked yet).
    STRUCTURED_FRACTION of them come from the structured pools, the rest are random."""
    rng = np.random.default_rng(seed)
    pools = family_moves(n)
    seen = {key(p) for p in named_sets(n).values()}
    n_struct = round(STRUCTURED_FRACTION * count)
    out = []

    def accept(perms, fam):
        if (
            len({tuple(p) for p in perms.tolist()}) < len(perms)
            or key(perms) in seen
            or not generates_all(perms)
        ):
            return False
        seen.add(key(perms))
        out.append({"family": fam, "perms": perms.tolist()})
        return True

    while len(out) < n_struct:
        fam = str(rng.choice(sorted(pools)))
        pool = pools[fam]
        k = int(rng.integers(2, min(MAX_MOVES, len(pool)) + 1))
        accept(
            np.stack([pool[i] for i in rng.choice(len(pool), size=k, replace=False)]),
            fam,
        )
    while len(out) < count:
        k = int(rng.integers(2, MAX_MOVES + 1))
        perms = np.stack([rng.permutation(n) for _ in range(k)])
        if not (perms == np.arange(n)).all(axis=1).any():
            accept(perms, "random")
    rng.shuffle(out)
    return out


def analyze(
    perms: list[list[int]], seed: int = 0, per_d: int = 40, uniform: int = 300
) -> dict:
    """BFS one move set; return its diameter and fixed evaluation scrambles with exact distances.

    Scrambles: up to `per_d` states at each exact distance 1..diameter, plus `uniform` states
    drawn uniformly from all n! states.
    """
    perms = np.asarray(perms, dtype=np.int64)
    n = perms.shape[1]
    dist = bfs(perms)
    assert (dist >= 0).all(), "move set does not reach every state"
    rng = np.random.default_rng(seed)
    diam = int(dist.max())
    idx = [
        rng.choice(
            np.flatnonzero(dist == d),
            size=min(per_d, int((dist == d).sum())),
            replace=False,
        )
        for d in range(1, diam + 1)
    ]
    idx.append(rng.choice(len(dist), size=uniform, replace=False))
    tags = np.concatenate(
        [
            np.zeros(sum(len(i) for i in idx[:-1]), dtype=np.int8),
            np.ones(uniform, dtype=np.int8),
        ]
    )
    idx = np.concatenate(idx)
    return {
        "diameter": diam,
        "histogram": np.bincount(dist.astype(np.int64)).tolist(),
        "eval_states": unrank(idx, n).tolist(),
        "eval_dist": dist[idx].astype(int).tolist(),
        "eval_uniform": tags.tolist(),  # 1 = uniform random state, 0 = distance-bucket state
    }


# ----- locality-limited move sets (the r sweep) ---------------------------------------------


def support(perm) -> int:
    """Number of positions a move changes."""
    p = np.asarray(perm)
    return int((p != np.arange(len(p))).sum())


def random_local_move(n: int, r: int, rng: np.random.Generator) -> np.ndarray:
    """A random move that changes exactly s positions, s uniform in [2, r]."""
    s = int(rng.integers(2, r + 1))
    pos = rng.choice(n, size=s, replace=False)
    while (
        True
    ):  # random derangement of the chosen positions, so exactly s of them change
        shuffled = rng.permutation(pos)
        if (shuffled != pos).all():
            break
    p = np.arange(n)
    p[pos] = shuffled
    return p


def local_candidates(
    n: int, count: int, r: int, seed: int = 0, k_max: int = MAX_MOVES
) -> list[dict]:
    """`count` distinct move sets whose moves each change at most r positions and together reach
    every state. Swaps alone need at least n-1 moves to reach every state, so the number of moves
    is drawn from [k_min, k_max] with k_min = n-1 when r = 2, else 2."""
    rng = np.random.default_rng(seed)
    k_min = n - 1 if r == 2 else 2
    seen, out = set(), []
    while len(out) < count:
        k = int(rng.integers(k_min, k_max + 1))
        perms = np.stack([random_local_move(n, r, rng) for _ in range(k)])
        if (
            len({tuple(p) for p in perms.tolist()}) < k
            or key(perms) in seen
            or not generates_all(perms)
        ):
            continue
        seen.add(key(perms))
        out.append({"family": f"local_r{r}", "perms": perms.tolist()})
    return out


def named_within(n: int, r: int) -> dict[str, np.ndarray]:
    """Named puzzles whose every move changes at most r positions (test-only extras)."""
    return {
        k: v
        for k, v in named_sets(n).items()
        if max(support(p) for p in v) <= r and len(v) <= MAX_MOVES
    }


# ----- puzzles too large for BFS (n >= 13) -------------------------------------------------------


def est_diameter(n: int, k: int) -> int:
    """Rough diameter for a random move set of k moves on n pieces: the depth at which a tree with
    branching k - 1 covers all n! states. Only used to size scrambles and step caps."""
    from math import lgamma, log

    return int(np.ceil(lgamma(n + 1) / log(max(k - 1, 2))))


def walk_analysis(
    perms: list[list[int]],
    seed: int = 0,
    per_d: int = 40,
    uniform: int = 300,
    max_d: int = 7,
) -> dict:
    """Stand-in for `analyze` when BFS is impossible. Evaluation states: random walks of exactly d
    moves from solved for d = 1..max_d (true distance <= d; "eval_dist" holds d), plus uniformly random
    permutations (always reachable: the move set generates S_n). Walks use inverse moves, so the
    real moves undo them: true distance <= d even when the move set is not closed under inverses."""
    P = np.argsort(
        np.asarray(perms, dtype=np.int64), 1
    )  # inverse moves: a d-step walk is <= d moves from solved
    k, n = P.shape
    rng = np.random.default_rng(seed)
    states, dist = [], []
    for d in range(1, max_d + 1):
        s = np.tile(np.arange(n), (per_d, 1))
        for _ in range(d):
            g = P[rng.integers(k, size=per_d)]
            s = np.take_along_axis(s, g, 1)
        states.append(s)
        dist += [d] * per_d
    states.append(np.stack([rng.permutation(n) for _ in range(uniform)]))
    dist += [-1] * uniform
    return {
        "diameter": est_diameter(n, k),
        "estimated": True,
        "eval_states": np.concatenate(states).tolist(),
        "eval_dist": dist,
        "eval_uniform": [0] * (per_d * max_d) + [1] * uniform,
    }
