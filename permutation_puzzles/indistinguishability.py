"""Explicit states which RelNet cannot distinguish, with distance certificates.

The construction uses directed generators, not inverse closure. The lower bound
is a mathematical certificate for this family, not an estimated puzzle distance.
"""

import math, json, argparse
from fractions import Fraction
import numpy as np


def cycle_lengths(p):
    visited = set()
    lengths = []
    for start in range(len(p)):
        if start in visited:
            continue
        cursor, length = start, 0
        while cursor not in visited:
            visited.add(cursor)
            length += 1
            cursor = int(p[cursor])
        assert cursor == start
        lengths.append(length)
    return sorted(lengths)


def explicit_generators(n):
    """c(i)=i+1; d=c^5 tau, with tau following c^5's cyclic order on {0,1,2}."""
    assert n >= 12 and n % 2 == 0 and math.gcd(n, 5) == 1
    identity = np.arange(n)
    inverse_five = pow(5, -1, n)
    order = sorted([0, 1, 2], key=lambda v: (v * inverse_five) % n)
    tau = identity.copy()
    tau[order] = np.roll(order, -1)
    first = (identity + 1) % n
    second = (tau + 5) % n
    assert np.array_equal((second - 5) % n, tau)
    return np.stack([first, second]), tau


def cyclic_disorder(state):
    """Number of label triples whose circular order opposes the identity.

    For positions i<j<k, the triple is reversed iff, measured clockwise from
    state[i], state[j] lies after state[k]. Sum inversions in each offset tail.
    Workspace is O(n^2); this transparent implementation uses O(n^3) work.
    """
    state = np.asarray(state)
    assert np.issubdtype(state.dtype, np.integer)
    state = state.astype(np.int64, copy=False)
    n = len(state)
    assert np.array_equal(np.sort(state), np.arange(n))
    count = 0
    for i in range(n - 2):
        offset = (state[i + 1 :] - int(state[i])) % n
        count += int(np.triu(offset[:, None] > offset[None, :], 1).sum())
    return count


def distance_certificate(state):
    n = len(state)
    assert n > 3
    disorder = cyclic_disorder(state)
    maximum_change = 2 * (n - 3)
    lower = (disorder + maximum_change - 1) // maximum_change
    parity = (n - len(cycle_lengths(state))) % 2
    lower += (parity - lower) % 2
    return {
        "cyclic_disorder": disorder,
        "max_disorder_change_per_move": maximum_change,
        "state_parity": parity,
        "distance_lower_bound": lower,
    }


def is_alias(state, perms):
    n = len(state)
    neighbors = np.stack(
        [
            np.arange(n),
            state,
            np.argsort(state),
            perms[0],
            np.argsort(perms[0]),
            perms[1],
            np.argsort(perms[1]),
        ],
        axis=1,
    )
    return bool((np.diff(np.sort(neighbors, axis=1), axis=1) != 0).all())


def asymptotic_certificate(n, same_cycle_type):
    assert n >= 22 and n % 2 == 0 and math.gcd(n, 5) == 1
    if same_cycle_type:
        m = n // 2
        denominator = 28800 * math.prod(range(m - 4, m + 1)) ** 2
        parity = 0
    else:
        denominator = 120 * math.prod(range(n - 4, n + 1))
        parity = 1
    # B/n! = 1/denominator; P[T < binom(n,3)/4] <= exp(-n/72).
    log_margin = n / 72 - math.log(denominator)
    assert log_margin > 0
    bound = Fraction(math.comb(n, 3), 8 * (n - 3))
    lower = math.ceil(bound)
    lower += (parity - lower) % 2
    return {
        "n": n,
        "same_cycle_type": same_cycle_type,
        "alias_fraction_lower_bound_denominator": str(denominator),
        "log_alias_fraction_minus_log_bad_probability": log_margin,
        "distance_lower_bound": lower,
        "unrounded_distance_bound": str(bound),
        "balanced_pair_mse_floor": str(Fraction((lower - 2) ** 2, 4)),
    }


def near_reversal(n):
    assert n >= 24 and n % 4 == 0 and math.gcd(n, 5) == 1
    quarter = n // 4
    p = np.arange(n)
    for start in (0, quarter):
        block = np.arange(start, start + quarter)
        p[block] = np.roll(block, -1)
    return n - 1 - p


def forbidden_neighbors(perms):
    return np.concatenate([perms, np.argsort(perms, axis=1)], axis=0).T


def bad_sources(state, forbidden):
    return np.flatnonzero((state[:, None] == forbidden).any(1))


def conjugate_swap(state, v, w):
    swap = np.arange(len(state))
    swap[v], swap[w] = w, v
    return swap[state[swap]]


def repair_choices(state, forbidden, v):
    inverse = np.argsort(state)
    previous, following = int(inverse[v]), int(state[v])
    excluded = {v, previous, following}
    excluded.update(forbidden[previous].tolist())
    excluded.update(forbidden[following].tolist())
    excluded.update(state[forbidden[v]].tolist())
    excluded.update(inverse[forbidden[v]].tolist())
    assert len(excluded) <= 19
    return [w for w in range(len(state)) if w not in excluded]


def construct(n, maximize_potential=False):
    perms, _ = explicit_generators(n)
    forbidden = forbidden_neighbors(perms)
    state = near_reversal(n)
    assert cycle_lengths(state) == [n // 2, n // 2]
    bad = bad_sources(state, forbidden)
    assert bad.tolist() == [n // 2, n // 2 + 2, n - 3, n - 1]
    trace = []
    for _ in range(4):
        bad = bad_sources(state, forbidden)
        if len(bad) == 0:
            break
        if maximize_potential:
            endpoints = sorted(set(bad.tolist()) | set(state[bad].tolist()))
            candidates = [
                (cyclic_disorder(conjugate_swap(state, v, w)), v, w)
                for v in endpoints
                for w in repair_choices(state, forbidden, v)
            ]
            _, v, w = max(candidates)
        else:
            v = int(state[bad[0]])
            w = repair_choices(state, forbidden, v)[0]
        candidate = conjugate_swap(state, v, w)
        after = bad_sources(candidate, forbidden)
        assert len(after) < len(bad)
        trace.append({"swap": [v, w], "bad_before": len(bad), "bad_after": len(after)})
        state = candidate
    assert is_alias(state, perms)
    assert cycle_lengths(state) == [n // 2, n // 2]
    return state, trace


def analytic_lower_bound(n):
    # Two (n/4)-cycles require n/2-2 adjacent swaps. Each changes T by n-2.
    # Four repairs affect at most four labels each: <=16 binom(n-1,2).
    lower_potential = (
        math.comb(n, 3) - (n // 2 - 2) * (n - 2) - 16 * math.comb(n - 1, 2)
    )
    return lower_potential, Fraction(lower_potential, 2 * (n - 3))


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--n", type=int, default=24)
    a = p.parse_args()
    moves, _ = explicit_generators(a.n)
    state, trace = construct(a.n, maximize_potential=a.n == 24)
    near = (np.arange(a.n) - 2) % a.n
    assert is_alias(near, moves) and is_alias(state, moves)
    print(
        json.dumps(
            dict(
                moves=moves.tolist(),
                near=near.tolist(),
                far=state.tolist(),
                near_distance=2,
                certificate=distance_certificate(state),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
