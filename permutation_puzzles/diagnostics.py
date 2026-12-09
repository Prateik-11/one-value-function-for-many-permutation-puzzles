"""Bounded fine-control depth, with censoring preserved explicitly."""

import math
import numpy as np
from itertools import combinations
from .inverse_moves import inverse_closed
from .io import save_json

N, CAP, MAX_DEPTH = 16, 3_000_000, 12
SHIFT = np.arange(N, dtype=np.uint64) * np.uint64(4)


def encode(states):
    return (states.astype(np.uint64) << SHIFT).sum(1, dtype=np.uint64)


def decode(codes):
    return ((codes[:, None] >> SHIFT) & np.uint64(15)).astype(np.int8)


def cycles(p):
    seen, out = [False] * len(p), []
    for i in range(len(p)):
        if not seen[i]:
            j, c = i, 0
            while not seen[j]:
                seen[j], j, c = True, p[j], c + 1
            out.append(c)
    return out


def bfs(perms):
    """Exact ball sizes and min support per depth until the frontier would exceed CAP."""
    P = np.asarray(perms, dtype=np.int64)
    ident = np.arange(N, dtype=np.int8)
    seen = encode(ident[None])
    frontier = ident[None]
    sizes, min_support = [1], [0]
    for _ in range(MAX_DEPTH):
        if len(frontier) * len(P) > CAP * 4:
            break
        succ = frontier[:, P].reshape(-1, N)  # state[perm] for every move
        codes = np.unique(encode(succ))
        codes = codes[~np.isin(codes, seen, assume_unique=True)]
        if len(codes) == 0:
            break
        seen = np.union1d(seen, codes)
        frontier = decode(codes)
        sizes.append(len(codes))
        min_support.append(int((frontier != ident).sum(1).min()))
    return sizes, min_support


def features(raw):
    closed = inverse_closed(raw)
    k = len(closed)
    supp = [sum(i != v for i, v in enumerate(p)) for p in raw]
    cyc = [cycles(p) for p in raw]
    order = [math.lcm(*c) for c in cyc]
    ntc = [sum(c > 1 for c in cs) for cs in cyc]
    disp = [max(abs(i - v) for i, v in enumerate(p)) for p in raw]
    even = all(sum(c - 1 for c in cs) % 2 == 0 for cs in cyc)
    A = [np.asarray(p) for p in raw]
    pairs = list(combinations(range(len(raw)), 2))
    commute = (
        np.mean([np.array_equal(A[a][A[b]], A[b][A[a]]) for a, b in pairs])
        if pairs
        else 1.0
    )
    S = [set(np.nonzero(a != np.arange(N))[0]) for a in A]
    overlap = np.mean([bool(S[a] & S[b]) for a, b in pairs]) if pairs else 0.0
    sizes, ms = bfs(closed)
    ratios = [sizes[d] / sizes[d - 1] for d in range(2, len(sizes))]
    branch = ratios[-1] if ratios else float(k)
    ball = sum(sizes)
    diam_est = (len(sizes) - 1) + math.log(
        math.factorial(N) / 2 ** (not even) / ball
    ) / math.log(max(branch, 1.01))
    fc = next((d for d, s in enumerate(ms) if d > 0 and s <= 3), None)
    fc4 = next((d for d, s in enumerate(ms) if d > 0 and s <= 4), None)
    return {
        "k_raw": len(raw),
        "k_closed": k,
        "involutions": sum(o == 2 for o in order),
        "all_even": even,
        "support_mean": float(np.mean(supp)),
        "support_min": min(supp),
        "support_max": max(supp),
        "order_mean": float(np.mean(order)),
        "order_max": max(order),
        "log_order_mean": float(np.mean(np.log(order))),
        "cycles_mean": float(np.mean(ntc)),
        "disp_max": max(disp),
        "disp_mean": float(np.mean(disp)),
        "commute_frac": float(commute),
        "overlap_frac": float(overlap),
        "ball_sizes": sizes,
        "bfs_depth": len(sizes) - 1,
        "branch_eff": float(branch),
        "branch_ratio": float(branch / max(k - 1, 1)),
        "diam_est": float(diam_est),
        "min_support_by_depth": ms,
        "min_support_reached": min(ms[1:]) if len(ms) > 1 else N,
        "fine_control_depth": fc,
        "fine_control_depth4": fc4,
        "fc_or_beyond": fc
        if fc is not None
        else len(sizes),  # censored at BFS depth + 1
    }


def fine_control(cohort, output):
    from .data import cohort as load
    from .io import ROOT, digest, sources
    from .checkpoint import StopRequest
    from pathlib import Path
    import json, fcntl

    cases = load(cohort)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    identity = dict(
        cohort_sha256=digest(ROOT / f"datasets/{cohort}.json.gz"),
        sources=sources(),
        cap=CAP,
        max_depth=MAX_DEPTH,
    )
    stop = StopRequest()
    stop.install()
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = (
            json.loads(path.read_text())
            if path.exists()
            else dict(identity=identity, features=[], complete=False)
        )
        assert record["identity"] == identity
        for i in range(len(record["features"]), len(cases["sets"])):
            stop.check()
            record["features"].append(features(cases["sets"][i]))
            save_json(path, record)
            print(f"{i + 1}/{len(cases['sets'])} sets", flush=True)
        record["complete"] = True
        save_json(path, record)
