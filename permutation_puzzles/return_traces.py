"""Context-conditioned, variance-normalized return traces in three S_n irreps.

For row permutation matrices R(g)[i,g[i]]=1, A=mean_g R(g), and
an orthogonal projector P onto one irreducible subrepresentation of dimension d,
the features are sqrt(d)*trace(R(s) P A**l)/||P A**l||_F. Under uniform S_n,
each active feature has mean zero and variance one by Schur orthogonality.
Matrices are projected and normalized at every multiplication, in float64.

These are classical representation-theoretic features, not a new Fourier basis.
Only generators enter preprocessing; no puzzle distances or query states do.
"""

from dataclasses import dataclass
import time

import numpy as np

from permutation_puzzles.relaxed_distances import pair_index

FEATURE_CONFIG = {
    "max_power": 40,
    "zero_norm_threshold": 1e-13,
    "query_chunk": 128,
    "construction_dtype": "float64",
}
KINDS = ("standard", "symmetric_pair", "antisymmetric_pair")


class Subspace:
    def __init__(self, n, kind):
        assert n >= 4 and kind in KINDS
        self.n, self.kind = n, kind
        if kind == "standard":
            self.size, self.dimension = n, n - 1
            self.q = np.ones((n, 1)) / np.sqrt(n)
        else:
            self.left, self.right = np.where(~np.eye(n, dtype=bool))
            self.size = len(self.left)
            self.swap = pair_index(self.right, self.left, n)
            self.sign = 1 if kind == "symmetric_pair" else -1
            u = np.eye(n)[self.left] + self.sign * np.eye(n)[self.right]
            if self.sign == -1:
                u = u[:, :-1]  # remove the sole linear dependence
            self.q = np.linalg.qr(u, mode="reduced")[0]
            self.dimension = (
                n * (n - 3) // 2 if self.sign == 1 else (n - 1) * (n - 2) // 2
            )

    def project(self, a):
        """Orthogonal two-sided projection, without forming a dense projector."""
        if self.kind != "standard":
            a = (a + self.sign * a[self.swap]) / 2
            a = (a + self.sign * a[:, self.swap]) / 2
        a = a - self.q @ (self.q.T @ a)
        return a - (a @ self.q) @ self.q.T

    def induced(self, perms):
        if self.kind == "standard":
            return perms
        return pair_index(perms[:, self.left], perms[:, self.right], self.n)


@dataclass
class FourierBlock:
    kind: str
    dimension: int
    matrices: np.ndarray
    log_norm: np.ndarray
    active: np.ndarray


class FourierContext:
    """Prepared matrices for one exact generator set, reusable across query states."""

    def __init__(self, perms, max_power=FEATURE_CONFIG["max_power"], kinds=KINDS):
        start = time.monotonic()
        self.perms = np.asarray(perms, dtype=np.int64)
        self.k, self.n = self.perms.shape
        assert self.n >= 4 and self.k > 0 and max_power > 0
        assert np.array_equal(
            np.sort(self.perms, axis=1), np.tile(np.arange(self.n), (self.k, 1))
        )
        assert len({tuple(row) for row in self.perms}) == self.k
        assert len(set(kinds)) == len(kinds) and set(kinds) <= set(KINDS)
        self.max_power, self.blocks = max_power, []
        for kind in kinds:
            subspace = Subspace(self.n, kind)
            a = subspace.project(np.eye(subspace.size)) / np.sqrt(subspace.dimension)
            inverses = np.argsort(subspace.induced(self.perms), axis=1)
            log_norm = 0.5 * np.log(subspace.dimension)
            matrices, logs, active = [], [], []
            alive = True
            for _ in range(max_power):
                if alive:
                    b = np.zeros_like(a)
                    for inverse in inverses:
                        b += a[:, inverse]
                    a = subspace.project(b / self.k)
                    norm = np.linalg.norm(a)
                    alive = norm > FEATURE_CONFIG["zero_norm_threshold"]
                    if alive:
                        a /= norm
                        log_norm += np.log(norm)
                    else:
                        a.fill(0)
                        log_norm = -np.inf
                matrices.append(a.copy())
                logs.append(log_norm)
                active.append(alive)
            self.blocks.append(
                FourierBlock(
                    kind,
                    subspace.dimension,
                    np.stack(matrices),
                    np.array(logs),
                    np.array(active),
                )
            )
        self.cost = {
            "n": self.n,
            "k": self.k,
            "max_power": max_power,
            "kinds": list(kinds),
            "seconds": time.monotonic() - start,
            "matrix_bytes": sum(b.matrices.nbytes for b in self.blocks),
            "inactive_powers": {b.kind: int((~b.active).sum()) for b in self.blocks},
        }

    def traces(self, states):
        """Return standardized traces [state, irrep, power], evaluated in float64."""
        s = np.asarray(states, dtype=np.int64)
        assert s.ndim == 2 and s.shape[1] == self.n
        assert np.array_equal(
            np.sort(s, axis=1), np.tile(np.arange(self.n), (len(s), 1))
        )
        result = np.empty((len(s), len(self.blocks), self.max_power))
        for block_index, block in enumerate(self.blocks):
            subspace = Subspace(self.n, block.kind)
            source = np.arange(subspace.size)
            for offset in range(0, len(s), FEATURE_CONFIG["query_chunk"]):
                batch = s[offset : offset + FEATURE_CONFIG["query_chunk"]]
                target = subspace.induced(batch)
                # trace(R(s) C) = sum_i C[s[i], i], also for ordered pairs.
                value = block.matrices[:, target, source].sum(-1).T
                result[offset : offset + len(batch), block_index] = (
                    np.sqrt(block.dimension) * value
                )
        return result

    def features(self, states):
        """Readout inputs: compressed standardized traces and generator metadata.

        The norm is needed because a unit signal at power l has a different interpretation
        for a slowly mixing and a rapidly mixing context. An explicit activity indicator
        distinguishes a numerically zero operator from an observed zero trace.
        """
        z = self.traces(states).reshape(len(states), -1)
        logs = np.maximum(np.concatenate([b.log_norm for b in self.blocks]), -80.0)
        active = np.concatenate([b.active for b in self.blocks]).astype(float)
        metadata = np.concatenate([logs, active, [np.log(self.n), np.log(self.k)]])
        return np.concatenate(
            [np.arcsinh(z), np.broadcast_to(metadata, (len(z), len(metadata)))], axis=1
        ).astype(np.float32)
