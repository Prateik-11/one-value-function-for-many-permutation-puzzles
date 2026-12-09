"""Small exact-reference problems and saved teacher labels for backbone transfer.

Token swapping uses exact shortest paths on the full S8 graph. QAP/TSP use
local-search basin cost as the learning target, not their cheaply computed energy.
Exact global optima are saved only as evaluation references, never model inputs.
"""

import argparse
import ctypes
import hashlib
import itertools
import json
import os
import subprocess
import time
from math import factorial

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from permutation_puzzles.permutations import rank, unrank
from permutation_puzzles.checkpoint import InterruptedRun, StopRequest
from permutation_puzzles.transfer_config import CONFIG, ROOT, STORE

_NATIVE = None


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def swaps(n):
    edges = list(itertools.combinations(range(n), 2))
    moves = np.tile(np.arange(n), (len(edges), 1))
    for i, (a, b) in enumerate(edges):
        moves[i, [a, b]] = moves[i, [b, a]]
    return moves, edges


def reversals(n):
    # Fix position 0. Each pair of nonadjacent tour edges gives one 2-opt move.
    moves = []
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            p = np.arange(n)
            p[i + 1 : j + 1] = p[i + 1 : j + 1][::-1]
            moves.append(p)
    assert len(moves) == n * (n - 3) // 2
    return np.stack(moves)


def energy(task, states, a, b):
    """Normalized objective (tour length/n or QAP sum/n^2)."""
    states = np.asarray(states)
    if task == "tsp":
        return b[states, np.roll(states, -1, axis=-1)].mean(-1)
    assert task == "qap"
    assigned = b[states[..., :, None], states[..., None, :]]
    return (a * assigned).mean(axis=(-1, -2))


def descend(task, states, moves, a, b, steps):
    current = states.copy()
    cost = energy(task, current, a, b)
    for _ in range(steps):
        candidates = current[:, moves]
        values = energy(task, candidates, a, b)
        choice = values.argmin(1)
        best = values[np.arange(len(current)), choice]
        improve = best < cost - 1e-10
        if not improve.any():
            break
        current[improve] = candidates[np.arange(len(current)), choice][improve]
        cost[improve] = best[improve]
    return current, cost


def tsp_optimum(distances):
    """Held-Karp DP; returns normalized minimum Hamiltonian cycle length."""
    n = len(distances)
    table = np.full((1 << (n - 1), n - 1), np.inf)
    for j in range(n - 1):
        table[1 << j, j] = distances[0, j + 1]
    for bits in range(1, 1 << (n - 1)):
        for j in range(n - 1):
            if not bits & (1 << j):
                continue
            prev = bits ^ (1 << j)
            if prev:
                indices = [k for k in range(n - 1) if prev & (1 << k)]
                table[bits, j] = min(
                    table[prev, k] + distances[k + 1, j + 1] for k in indices
                )
    return float(np.min(table[-1] + distances[1:, 0]) / n)


def tsp_optimum_native(distances):
    """Same exact recurrence in C++; compile on the compute node once per source hash."""
    global _NATIVE
    if _NATIVE is None:
        source = ROOT / "permutation_puzzles/transfer_heldkarp.cpp"
        binary = STORE / "tools" / ("heldkarp_" + file_hash(source)[:16] + ".so")
        binary.parent.mkdir(parents=True, exist_ok=True)
        if not binary.exists():
            temporary = binary.with_suffix(f".{os.getpid()}.tmp.so")
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    str(source),
                    "-o",
                    str(temporary),
                ],
                check=True,
            )
            os.replace(temporary, binary)
        _NATIVE = ctypes.CDLL(str(binary)).held_karp
        _NATIVE.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int]
        _NATIVE.restype = ctypes.c_double
    matrix = np.ascontiguousarray(distances, dtype=np.float64)
    assert matrix.shape == (len(matrix), len(matrix)) and 2 <= len(matrix) <= 20
    value = _NATIVE(matrix.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(matrix))
    assert np.isfinite(value)
    return value


def topology(rng, n, edges):
    # A randomly relabeled spanning tree plus n//3 extra edges.
    order = rng.permutation(n)
    selected = {
        tuple(sorted((int(order[i]), int(order[rng.integers(i)])))) for i in range(1, n)
    }
    remaining = [edge for edge in edges if edge not in selected]
    selected.update(
        remaining[i] for i in rng.choice(len(remaining), n // 3, replace=False)
    )
    return [i for i, edge in enumerate(edges) if edge in selected]


def prepare(task, smoke=False, stop=None):
    folder = STORE / ("pilot_data" if smoke else "data") / task
    folder.mkdir(parents=True, exist_ok=True)
    spec = {"task": task, "config": CONFIG, "smoke": smoke}
    sources = {
        name: file_hash(ROOT / name)
        for name in (
            "permutation_puzzles/transfer_data.py",
            "permutation_puzzles/transfer_heldkarp.cpp",
            "permutation_puzzles/permutations.py",
            "permutation_puzzles/transfer_config.py",
        )
    }
    manifest = folder / "manifest.json"
    if manifest.exists():
        assert json.loads(manifest.read_text()) == {
            "specification": spec,
            "sources": sources,
        }
    else:
        write_json(manifest, {"specification": spec, "sources": sources})
    n = CONFIG["tasks"][task]["n"]
    all_states = (
        unrank(np.arange(factorial(n)), n).astype(np.int16) if task != "tsp" else None
    )
    all_moves, edges = swaps(n)
    if task == "tokens":
        neighbors = np.stack(
            [rank(all_states[:, move]) for move in all_moves], 1
        ).astype(np.int32)
    seen = set()
    records = []
    for split_index, (split, count) in enumerate(CONFIG["instances"].items()):
        if smoke:
            count = {"train": 16, "validation": 4, "test": 4}[split]
        for index in range(count):
            if stop is not None:
                stop.check()
            path = folder / f"{split}_{index:03d}.npz"
            started = time.monotonic()
            if not path.exists():
                rng = np.random.default_rng(
                    np.random.SeedSequence(
                        [
                            CONFIG["data_seed"],
                            list(CONFIG["tasks"]).index(task),
                            split_index,
                            index,
                        ]
                    )
                )
                states = np.stack(
                    [rng.permutation(n) for _ in range(CONFIG["states_per_instance"])]
                ).astype(np.int16)
                a = np.zeros((n, n), np.float32)
                b = np.zeros_like(a)
                exact = np.empty(0, np.float32)
                family = {
                    "tokens": "sparse_graph",
                    "qap": "dense_uniform",
                    "tsp": "pending",
                }[task]
                if task == "tokens":
                    # Reject exact graph duplicates across splits, deterministically.
                    choice = topology(rng, n, edges)
                    signature = tuple(choice)
                    while signature in seen:
                        choice = topology(rng, n, edges)
                        signature = tuple(choice)
                    moves = all_moves[choice]
                    adj = neighbors[:, choice]
                    graph = csr_matrix(
                        (
                            np.ones(adj.size, np.int8),
                            (np.repeat(np.arange(len(adj)), len(choice)), adj.ravel()),
                        ),
                        shape=(len(adj), len(adj)),
                    )
                    exact = shortest_path(
                        graph, directed=False, unweighted=True, indices=0
                    ).astype(np.float32)
                    assert np.isfinite(exact).all() and exact[0] == 0
                    labels = exact[rank(states)] / n
                    opt = 0.0
                    initial = labels.copy()
                else:
                    if task == "qap":
                        for mat in (a, b):
                            upper = rng.uniform(0, 1, (n, n))
                            mat[:] = np.triu(upper, 1) + np.triu(upper, 1).T
                        moves = all_moves
                        opt = float(energy(task, all_states, a, b).min())
                    else:
                        family = CONFIG["tasks"][task]["families"][index % 2]
                        if family == "euclidean":
                            coords = rng.uniform(0, 1, (n, 2))
                            b[:] = np.linalg.norm(
                                coords[:, None] - coords[None, :], axis=-1
                            )
                        else:
                            assert family == "random_symmetric"
                            upper = np.triu(rng.uniform(0, 1, (n, n)), 1)
                            b[:] = upper + upper.T
                        for i in range(n):
                            a[i, (i + 1) % n] = a[(i + 1) % n, i] = 1
                        moves = reversals(n)
                        opt = tsp_optimum_native(b)
                    # Include near-local-minimum starts as well as random ones.
                    mid, _ = descend(task, states[: len(states) // 2], moves, a, b, 3)
                    states[: len(mid)] = mid
                    _, labels = descend(
                        task, states, moves, a, b, CONFIG["optimization_teacher_steps"]
                    )
                    initial = energy(task, states, a, b)
                    assert np.all(labels <= initial + 1e-7) and np.all(
                        labels >= opt - 1e-7
                    )
                with path.with_suffix(".tmp").open("wb") as stream:
                    np.savez_compressed(
                        stream,
                        states=states,
                        moves=moves.astype(np.int16),
                        a=a,
                        b=b,
                        labels=labels.astype(np.float32),
                        initial=initial.astype(np.float32),
                        optimum=np.float64(opt),
                        exact=exact,
                        family=np.array(family),
                        seconds=np.float64(time.monotonic() - started),
                    )
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(path.with_suffix(".tmp"), path)
            with np.load(path) as saved:
                if task == "tokens":
                    signature = tuple(
                        i
                        for i, move in enumerate(all_moves)
                        if any(np.array_equal(move, p) for p in saved["moves"])
                    )
                    assert signature not in seen
                    seen.add(signature)
                records.append(
                    {
                        "path": path.name,
                        "sha256": file_hash(path),
                        "split": split,
                        "label_min": float(saved["labels"].min()),
                        "label_max": float(saved["labels"].max()),
                        "optimum": float(saved["optimum"]),
                        "seconds": float(saved["seconds"]),
                    }
                )
            print(
                json.dumps(
                    {
                        "task": task,
                        "split": split,
                        "instance": index,
                        "seconds_this_attempt": time.monotonic() - started,
                    }
                ),
                flush=True,
            )
    write_json(
        folder / "complete.json",
        {"specification": spec, "sources": sources, "files": records},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=CONFIG["tasks"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--both", action="store_true")
    args = parser.parse_args()
    stop = StopRequest()
    stop.install()
    if args.both:
        prepare(args.task, True, stop)
        prepare(args.task, False, stop)
    else:
        prepare(args.task, args.smoke, stop)


if __name__ == "__main__":
    try:
        main()
    except InterruptedRun as exc:
        print(str(exc), flush=True)
        raise SystemExit(75)
