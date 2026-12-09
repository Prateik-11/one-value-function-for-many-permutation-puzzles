"""Exact-label, conditioning and value-iteration comparisons."""

from __future__ import annotations

import copy
import io
import time
from math import factorial

import numpy as np
import torch
import torch.nn.functional as F

from permutation_puzzles.diagnostic_search import beam
from permutation_puzzles.inverse_moves import inverse_closed
from permutation_puzzles.move_sets import est_diameter, local_candidates
from permutation_puzzles.permutations import unrank
from permutation_puzzles.exact_distances import distance_tables, rank_t
from permutation_puzzles.value_iteration import (
    pad_sets,
    scramble,
    successor_values,
    successors,
    value_of,
)

FOURIER_SPEC = {
    "d": 352,
    "d_pair": 176,
    "order": 2,
    "sign": True,
    "cross": True,
    "distances": False,
    "readout": "sets",
}
FOURIER_KS = (1, 2, 3, 4, 6, 8, 12, 16)
FOURIER_LONG_KS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
ARMS = {
    "relnet_vi": ("relnet", "vi"),
    "fourier_vi": ("fourier", "vi"),
    "relnet_exact": ("relnet", "exact"),
    "fourier_exact": ("fourier", "exact"),
    "fourier_double": ("fourier", "double"),
    "fourier_long_vi": ("fourier_long", "vi"),
    "fourier_exact_rank": ("fourier", "exact"),
    "fourier_exact_adv": ("fourier_adv", "exact"),
    "fourier_vi_rank": ("fourier", "vi"),
    "fourier_vi_adv": ("fourier_adv", "vi"),
    "fourier_exact_4x": ("fourier", "exact"),
    "fourier_exact_film": ("fourier_film", "exact"),
    "fourier_exact_shift": ("fourier_shift", "exact"),
    # full hypernetwork at n = 7 (run with --n 7; FourierNet reference is fourier_exact)
    "hyper_exact": ("hyper", "exact"),
    "concat_exact": ("concat", "exact"),
    "hyper_exact_4x": ("hyper", "exact"),
    "concat_exact_4x": ("concat", "exact"),
    "fourier_exact_ce": ("fourier_ce", "exact"),
    "fourier_exact_hlg": ("fourier_ce", "exact"),  # same, soft (HL-Gauss) labels
    "fourier_exact_ce_4x": ("fourier_ce", "exact"),  # hard labels, 4x updates
}
ARM_LOSS = {
    "fourier_exact_rank": "rank",
    "fourier_vi_rank": "rank",
    "fourier_exact_adv": "adv",
    "fourier_vi_adv": "adv",
    "fourier_exact_ce": "ce",
    "fourier_exact_hlg": "ce",
    "fourier_exact_ce_4x": "ce",
}
# per-arm overrides of SETTINGS (HL-Gauss: sigma / bin width 0.75, as in Farebrother et al. 2024)
ARM_SETTINGS = {"fourier_exact_hlg": {"ce_sigma": 0.75}}
ARM_STEP_MULT = {
    "fourier_exact_4x": 4,
    "hyper_exact_4x": 4,
    "concat_exact_4x": 4,
    "fourier_exact_ce_4x": 4,
}
SETTINGS = {
    "batch": 4096,
    "lr": 5e-4,
    "target_every": 100,
    "uniform_frac": 0.5,
    "scramble_cap": 50,
    "seed": 0,
    "n_seen": 20,
    "per_shell_state": 20,
    "per_shell_search": 2,
    "uniform_per_set": 10,
    "widths": (1, 4, 16, 64, 256),
    "seen_widths": (1, 16),
    "log_every": 250,
    "table_chunk": 16,
    "rank_parents": 512,
    "rank_weight": 1.0,
    "rank_temp": 1.0,
    "vi_slack": 0.5,
    "adv_hidden": 128,
    "num_classes": None,
    "ce_decode": "mean",
    "ce_extra_decodes": ("mode",),
    "ce_sigma": 0.0,
}


# ----- data -----------------------------------------------------------------------------------


def make_pool(n: int, count: int, seed: int, k_max: int = 4) -> list[list[list[int]]]:
    """`count` distinct move sets of 2..k_max moves (support <= n) that generate S_n, inverse-closed."""
    return [
        inverse_closed(c["perms"])
        for c in local_candidates(n, count, n, seed=seed, k_max=k_max)
    ]


def pad(sets, n, device):
    """pad_sets, trimmed to the largest real move count (pad_sets always pads to >= 10 slots)."""
    perms, mask = pad_sets(sets, n, device)
    m = int(mask.sum(1).max())
    return perms[:, :m].contiguous(), mask[:, :m].contiguous()


def build_tables(perms, mask, chunk: int) -> torch.Tensor:
    """(P, n!) int8 exact distances (rank of the identity is 0); every state must be reachable.
    Same Bellman iteration as tables.distance_tables, with the n! states enumerated once."""
    P, M, n = perms.shape
    N = factorial(n)
    states = torch.as_tensor(unrank(np.arange(N), n), device=perms.device)
    out = torch.empty((P, N), dtype=torch.int8, device=perms.device)
    for i in range(0, P, chunk):
        p, mk = perms[i : i + chunk], mask[i : i + chunk]
        c = len(p)
        succ = rank_t(
            states[None, None]
            .expand(c, M, N, n)
            .gather(3, p[:, :, None, :].expand(c, M, N, n))
        ).view(c, M * N)
        d = torch.full((c, N), 127, dtype=torch.int16, device=perms.device)
        d[:, 0] = 0
        while True:
            nb = d.gather(1, succ).view(c, M, N).masked_fill(~mk[:, :, None], 127)
            new = torch.minimum(d, (nb.min(1).values + 1).clamp(max=127))
            if torch.equal(new, d):
                break
            d = new
        out[i : i + c] = torch.where(d >= 127, torch.full_like(d, -1), d).to(torch.int8)
    assert (out >= 0).all(), "a move set does not reach every state"
    return out


# ----- networks and targets -------------------------------------------------------------------


def _row_hash(perms: torch.Tensor) -> torch.Tensor:
    """(B, M, n) padded move sets -> (B,) int64 hash of the whole padded row (random linear
    combination, wraps on overflow; search.state_hash only covers 64 entries)."""
    flat = perms.reshape(perms.shape[0], -1)
    coef = torch.randint(
        1,
        2**62,
        (flat.shape[1],),
        generator=torch.Generator().manual_seed(2026),
        dtype=torch.int64,
    )
    return (flat * coef.to(flat.device)).sum(-1)


class PoolTables:
    """FourierNet operator tables for every move set of a fixed pool, built once and looked up by
    a hash of the padded move-set row (no per-chunk cache traffic)."""

    def __init__(self, bank, perms, mask, chunk: int = 256):
        from permutation_puzzles.fourier import TENSOR_FIELDS
        from permutation_puzzles.operator_features import Tables

        parts = [
            bank(perms[i : i + chunk], mask[i : i + chunk])
            for i in range(0, len(perms), chunk)
        ]
        cat = {
            f: (
                None
                if getattr(parts[0], f) is None
                else torch.cat([getattr(t, f) for t in parts])
            )
            for f in TENSOR_FIELDS
        }
        self.tables = Tables(parts[0].n, parts[0].ks, **cat)
        self.keys, self.order = _row_hash(perms).sort()
        self.bytes = sum(
            v.numel() * v.element_size() for v in cat.values() if v is not None
        )

    def film_c(self) -> torch.Tensor:
        """(U, 75) standardized move-set embedding for FiLM, built once from the tables: the 11 glob
        numbers, plus mean/std/min/max over positions of log1p(n diag A^k) and of the sign-twisted
        version for each walk length. Invariant to move order and to relabeling positions."""
        if getattr(self, "_c", None) is None:
            tb = self.tables
            n = tb.n
            parts = [tb.glob.float()]
            for k in (tb.k1, tb.k1s):
                r = torch.log1p(
                    n * torch.diagonal(k.float(), dim1=-2, dim2=-1).clamp(min=0)
                )  # (U, T, n)
                parts += [r.mean(-1), r.std(-1), r.amin(-1), r.amax(-1)]
            c = torch.cat(parts, 1)
            self._c = (c - c.mean(0)) / c.std(0).clamp(min=1e-6)
        return self._c

    def index(self, perms: torch.Tensor) -> torch.Tensor:
        h = _row_hash(perms)
        pos = torch.searchsorted(self.keys, h).clamp(max=len(self.keys) - 1)
        if not torch.equal(self.keys[pos], h):
            raise KeyError("move set not in the precomputed pool")
        return self.order[pos]


def _pool_fourier_class():
    from permutation_puzzles.operator_features import FourierNet

    class PoolFourierNet(FourierNet):
        """FourierNet whose forward(states, perms, mask) reads tables from an attached PoolTables."""

        pool: PoolTables | None = None

        def forward(self, states, perms, mask):
            return self.value(states, self.pool.tables, self.pool.index(perms))

    return PoolFourierNet


def _pool_fourier_adv_class():
    from permutation_puzzles.operator_features import mlp

    base = _pool_fourier_class()

    class PoolFourierAdvNet(base):
        """FourierNet with a dueling head: Q(s, g) = V(s) + A(s, g). A reads the shared trunk's
        embeddings of the parent and of the successor, [z(s o g) - z(s), z(s)], and is centered
        over the real moves of s (so mean_g A = 0 and V keeps its meaning)."""

        def __init__(self, *a, adv_hidden: int = 128, **kw):
            super().__init__(*a, **kw)
            z = 2 * self.ln.normalized_shape[0] + self.spec.glob
            self.adv = mlp(2 * z, adv_hidden, 1)

        def embed(self, states, perms, mask):
            """Trunk embedding z (B, 2d + glob); value = self.out(z). Same ops as FourierNet.value."""
            piece, pair, glob = self.features(
                states, self.pool.tables, self.pool.index(perms)
            )
            n = states.shape[1]
            off = ~torch.eye(n, dtype=torch.bool, device=states.device)
            t = self.phi1(piece)
            p = self.phi2(pair)
            p_mean = (p * off[None, :, :, None]).sum(2) / (n - 1)
            p_max = p.masked_fill(~off[None, :, :, None], float("-inf")).amax(2)
            t = self.ln(self.tok(torch.cat([t, p_mean, p_max], dim=-1)))
            return torch.cat([t.mean(1), t.amax(1), glob], dim=-1)

        def forward(self, states, perms, mask):
            return self.out(self.embed(states, perms, mask)).squeeze(-1)

        def v_and_adv(self, states, perms, mask, rows=None):
            """V for every state (B,) and centered A (R, M) for states[rows] (all if None);
            padding slots of A are +inf."""
            z = self.embed(states, perms, mask)
            v = self.out(z).squeeze(-1)
            rows = (
                torch.arange(len(states), device=states.device)
                if rows is None
                else rows
            )
            zs, pr, mk = z[rows], perms[rows], mask[rows]
            succ = successors(states[rows], pr)
            b, g = mk.nonzero(as_tuple=True)
            zg = self.embed(succ[b, g], pr[b], mk[b])
            a_real = self.adv(torch.cat([zg - zs[b], zs[b]], -1)).squeeze(-1).float()
            a = torch.zeros(mk.shape, device=states.device, dtype=a_real.dtype)
            a = a.index_put((b, g), a_real)
            mean = a.sum(1, keepdim=True) / mk.sum(1, keepdim=True).clamp(min=1)
            return v, (a - mean).masked_fill(~mk, float("inf"))

        @torch.no_grad()
        def q_values(self, states, perms, mask):
            """(B, M) Q(s, g) = V(s) + A(s, g); lower is better; padding +inf."""
            v, a = self.v_and_adv(states, perms, mask)
            return v.float().unsqueeze(1) + a

    return PoolFourierAdvNet


def _pool_fourier_ce_class():
    from permutation_puzzles.operator_features import mlp

    base = _pool_fourier_class()

    class PoolFourierCENet(base):
        """FourierNet with a multiclass head: class c = exact distance c (0 = solved, K-1 = K-1 or more).
        Same trunk as FourierNet; the last layer outputs K logits instead of one value.
        forward() returns a scalar score so search and diagnostics are unchanged:
          decode "mean": expected distance sum_c c * p(c)
          decode "mode": argmax_c p(c), ties broken by the expected distance (+ 1e-3 * mean)."""

        def __init__(self, *a, num_classes: int, decode: str = "mean", **kw):
            super().__init__(*a, **kw)
            d = self.ln.normalized_shape[0]
            self.num_classes, self.decode = int(num_classes), decode
            self.out = mlp(
                2 * d + self.spec.glob, 2 * d, self.num_classes
            )  # FourierNet's value head, K outputs
            self.register_buffer(
                "classes",
                torch.arange(self.num_classes, dtype=torch.float32),
                persistent=False,
            )

        def embed(self, states, perms, mask):
            """Trunk embedding (B, 2d + glob). Same ops as FourierNet.value before its last MLP."""
            piece, pair, glob = self.features(
                states, self.pool.tables, self.pool.index(perms)
            )
            n = states.shape[1]
            off = ~torch.eye(n, dtype=torch.bool, device=states.device)
            t = self.phi1(piece)
            p = self.phi2(pair)
            p_mean = (p * off[None, :, :, None]).sum(2) / (n - 1)
            p_max = p.masked_fill(~off[None, :, :, None], float("-inf")).amax(2)
            t = self.ln(self.tok(torch.cat([t, p_mean, p_max], dim=-1)))
            return torch.cat([t.mean(1), t.amax(1), glob], dim=-1)

        def logits(self, states, perms, mask):
            return self.out(self.embed(states, perms, mask))

        def decode_logits(self, logits, decode=None):
            prob = logits.float().softmax(-1)
            mean = prob @ self.classes
            if (decode or self.decode) == "mean":
                return mean
            if (decode or self.decode) == "mode":
                return prob.argmax(-1).float() + 1e-3 * mean
            raise ValueError(decode)

        def forward(self, states, perms, mask):
            return self.decode_logits(self.logits(states, perms, mask))

    return PoolFourierCENet


FILM_C_DIM, FILM_HIDDEN = 75, 128


def _pool_fourier_film_class():
    base = _pool_fourier_class()

    class PoolFourierFiLMNet(base):
        """FourierNet with FiLM: a move-set embedding c (PoolTables.film_c) gives h' = gamma(c) * h + beta(c)
        at four points: phi1 out, phi2 out, after ln(tok), out's hidden layer. The generator's last layer
        starts at zero, so at init this is exactly FourierNet. shift_only: gamma fixed at 1 (control)."""

        def __init__(self, *a, shift_only: bool = False, **kw):
            super().__init__(*a, **kw)
            d, dp = self.ln.normalized_shape[0], self.phi2[-1].out_features
            self.film_dims = (d, dp, d, self.out[0].out_features)
            self.shift_only = shift_only
            self.gen = torch.nn.Sequential(
                torch.nn.Linear(FILM_C_DIM, FILM_HIDDEN),
                torch.nn.ReLU(),
                torch.nn.Linear(FILM_HIDDEN, 2 * sum(self.film_dims)),
            )
            torch.nn.init.zeros_(self.gen[-1].weight)
            torch.nn.init.zeros_(self.gen[-1].bias)

        def film(self, idx):
            """[(gamma, beta)] per modulation point, each (B, dim)."""
            out = self.gen(self.pool.film_c()[idx])
            dg, db = out.split(sum(self.film_dims), -1)
            gam = torch.ones_like(dg) if self.shift_only else 1.0 + dg
            return list(
                zip(gam.split(self.film_dims, -1), db.split(self.film_dims, -1))
            )

        def forward(self, states, perms, mask):
            idx = self.pool.index(perms)
            piece, pair, glob = self.features(states, self.pool.tables, idx)
            (g1, b1), (g2, b2), (g3, b3), (g4, b4) = self.film(idx)
            n = states.shape[1]
            off = ~torch.eye(n, dtype=torch.bool, device=states.device)
            t = self.phi1(piece) * g1[:, None] + b1[:, None]
            p = self.phi2(pair) * g2[:, None, None] + b2[:, None, None]
            p_mean = (p * off[None, :, :, None]).sum(2) / (n - 1)
            p_max = p.masked_fill(~off[None, :, :, None], float("-inf")).amax(2)
            t = (
                self.ln(self.tok(torch.cat([t, p_mean, p_max], dim=-1))) * g3[:, None]
                + b3[:, None]
            )
            z = torch.cat([t.mean(1), t.amax(1), glob], dim=-1)
            h = self.out[1](self.out[0](z)) * g4 + b4
            return self.out[2](h).squeeze(-1)

    return PoolFourierFiLMNet


# ----- full hypernetwork at n = 7 (reports/hyper_n7/README.md) --------------------------------------


class MoveSetEncoder(torch.nn.Module):
    """DeepSets over the real moves: each move's flattened permutation matrix -> MLP, masked mean,
    -> MLP, LayerNorm. (B, M, n) perms, (B, M) mask -> (B, d). Invariant to move order."""

    def __init__(self, n: int, d: int = 128):
        super().__init__()
        self.n = n
        self.phi = torch.nn.Sequential(
            torch.nn.Linear(n * n, d), torch.nn.ReLU(), torch.nn.Linear(d, d)
        )
        self.rho = torch.nn.Sequential(
            torch.nn.ReLU(),
            torch.nn.Linear(d, d),
            torch.nn.ReLU(),
            torch.nn.Linear(d, d),
        )
        self.ln = torch.nn.LayerNorm(d)

    def forward(self, perms, mask):
        x = F.one_hot(perms, self.n).flatten(-2).to(self.phi[0].weight.dtype)
        h = self.phi(x) * mask[..., None]
        return self.ln(self.rho(h.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)))


class HyperValueNet(torch.nn.Module):
    """Full hypernetwork: every weight of a per-move-set value MLP is generated from the move set,
    theta(Sigma) = A e(Sigma) + b. The generated net reads the one-hot state x (n^2):
    V = w3 . relu(W2 relu(W1 x + b1) + b2) + b3. b starts at a standard init of the target MLP, A at
    a small scale (about 10% of each layer's init std), so training starts near one shared MLP."""

    def __init__(
        self,
        n: int,
        hidden: int = 128,
        d: int = 128,
        chunk: int = 16384,
        spread: float = 0.1,
    ):
        super().__init__()
        self.n, self.H, self.chunk = n, hidden, chunk
        H, k = hidden, n * n
        self.shapes = [(H, k), (H,), (H, H), (H,), (1, H), (1,)]
        self.sizes = [int(np.prod(s)) for s in self.shapes]
        self.enc = MoveSetEncoder(n, d)
        self.head = torch.nn.Linear(d, sum(self.sizes))
        with torch.no_grad():
            init_b, init_w = [], []
            for shp, fan in zip(self.shapes, (k, k, H, H, H, H)):
                std = 1.0 / np.sqrt(fan)
                size = int(np.prod(shp))
                init_b.append(
                    torch.empty(size).uniform_(-std, std)
                    if len(shp) == 2
                    else torch.zeros(size)
                )
                init_w.append(torch.full((size,), spread * std / np.sqrt(d)))
            self.head.bias.copy_(torch.cat(init_b))
            self.head.weight.normal_().mul_(torch.cat(init_w)[:, None])

    def theta(self, perms, mask):
        return self.head(self.enc(perms, mask))

    def forward(self, states, perms, mask):
        return torch.cat(
            [
                self._forward(
                    states[i : i + self.chunk],
                    perms[i : i + self.chunk],
                    mask[i : i + self.chunk],
                )
                for i in range(0, len(states), self.chunk)
            ]
        )

    def _forward(self, states, perms, mask):
        B = len(states)
        W1, b1, W2, b2, w3, b3 = (
            t.view(B, *s)
            for t, s in zip(self.theta(perms, mask).split(self.sizes, -1), self.shapes)
        )
        x = F.one_hot(states, self.n).flatten(1).to(W1.dtype)
        h = torch.relu(torch.einsum("bhk,bk->bh", W1, x) + b1)
        h = torch.relu(torch.einsum("bij,bj->bi", W2, h) + b2)
        return (torch.einsum("boj,bj->bo", w3, h) + b3).squeeze(-1)


class ConcatValueNet(torch.nn.Module):
    """Control: one shared MLP on [one-hot state, e(Sigma)] (input conditioning), same encoder."""

    def __init__(self, n: int, hidden: int = 512, d: int = 128):
        super().__init__()
        self.n = n
        self.enc = MoveSetEncoder(n, d)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(n * n + d, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, 1),
        )

    def forward(self, states, perms, mask):
        x = F.one_hot(states, self.n).flatten(1).to(self.mlp[0].weight.dtype)
        return self.mlp(torch.cat([x, self.enc(perms, mask)], -1)).squeeze(-1)


def make_net(
    kind: str,
    adv_hidden: int = 128,
    n: int = 9,
    num_classes: int | None = None,
    decode: str = "mean",
) -> torch.nn.Module:
    if kind == "fourier_ce":
        if num_classes is None:
            raise ValueError("fourier_ce needs num_classes")
        return _pool_fourier_ce_class()(
            ks=FOURIER_KS, num_classes=num_classes, decode=decode, **FOURIER_SPEC
        )
    if kind == "hyper":
        return HyperValueNet(n)
    if kind == "concat":
        return ConcatValueNet(n)
    if kind in ("fourier_film", "fourier_shift"):
        return _pool_fourier_film_class()(
            ks=FOURIER_KS, shift_only=kind == "fourier_shift", **FOURIER_SPEC
        )
    if kind == "relnet":
        from permutation_puzzles.relnet import RelNet

        return RelNet(128, 4, 4)
    if kind == "fourier_adv":
        return _pool_fourier_adv_class()(
            ks=FOURIER_KS, adv_hidden=adv_hidden, **FOURIER_SPEC
        )
    ks = FOURIER_LONG_KS if kind == "fourier_long" else FOURIER_KS
    return _pool_fourier_class()(ks=ks, **FOURIER_SPEC)


def attach_pool(net, perms, mask) -> PoolTables:
    """Build the operator tables for every move set in (perms, mask) and attach them to net."""
    from permutation_puzzles.fourier import ProductionBank

    sp = net.spec
    net.pool = PoolTables(
        ProductionBank(net.bank.ks, sp.order, sp.sign, sp.distances), perms, mask
    )
    return net.pool


@torch.no_grad()
def targets(mode: str, net, target, s, perms, mask, exact=None) -> torch.Tensor:
    """Training targets for states s. exact: (B,) exact distances (mode "exact")."""
    n = s.shape[1]
    if mode == "exact":
        return exact.float()
    _, v_t = successor_values(target, s, perms, mask)
    if mode == "vi":
        y = 1.0 + v_t.clamp(min=0).min(1).values
    elif mode == "double":
        _, v_o = successor_values(net, s, perms, mask)
        y = 1.0 + v_t.gather(1, v_o.argmin(1, keepdim=True)).squeeze(1).clamp(min=0)
    else:
        raise ValueError(mode)
    return torch.where(
        (s == torch.arange(n, device=s.device)).all(1), torch.zeros_like(y), y
    )


@torch.no_grad()
def good_moves(
    mode: str,
    target,
    s,
    perms,
    mask,
    exact_d=None,
    exact_succ_d=None,
    slack: float = 0.5,
) -> torch.Tensor:
    """(B, M) bool: the moves a ranking loss should put first. "exact": successors one move closer
    (exact_d (B,), exact_succ_d (B, M)). Otherwise the target network's one-step lookahead: moves
    whose V_target(s o g) is within `slack` of the minimum. Solved parents get no good moves."""
    n = s.shape[1]
    if mode == "exact":
        good = mask & (exact_succ_d.long() == exact_d.long().unsqueeze(1) - 1)
    else:
        _, v_t = successor_values(target, s, perms, mask)
        v_t = v_t.clamp(min=0).masked_fill(~mask, float("inf"))
        good = mask & (v_t <= v_t.min(1, keepdim=True).values + slack)
    solved = (s == torch.arange(n, device=s.device)).all(1)
    return good & ~solved.unsqueeze(1)


def soft_class_targets(y: torch.Tensor, K: int, sigma: float) -> torch.Tensor:
    """(B,) distances -> (B, K) HL-Gauss targets: the mass of N(y, sigma^2) on each class's bin [c - 0.5, c + 0.5]
    (first bin open below, last open above), so every row sums to 1. sigma <= 0 gives one-hot labels."""
    y = y.float().clamp(0, K - 1)
    if sigma <= 0:
        return F.one_hot(y.round().long(), K).float()
    edges = torch.arange(K + 1, device=y.device, dtype=torch.float32) - 0.5
    cdf = 0.5 * (1 + torch.special.erf((edges[None] - y[:, None]) / (sigma * 2**0.5)))
    cdf[:, 0], cdf[:, -1] = 0.0, 1.0
    return cdf[:, 1:] - cdf[:, :-1]


def set_cross_entropy(
    scores: torch.Tensor, good: torch.Tensor, temp: float = 1.0
) -> torch.Tensor:
    """Mean over rows with at least one good move of -log sum_{g good} softmax(-scores / temp)_g.
    scores (B, M): lower = better, +inf on padding (padding never counts as good)."""
    keep = good.any(1)
    if not keep.any():
        return (
            scores.masked_fill(~torch.isfinite(scores), 0.0).sum() * 0.0
        )  # keeps the graph, no inf * 0
    logits = -scores[keep].float() / temp
    g = good[keep]
    return (
        torch.logsumexp(logits, 1)
        - torch.logsumexp(logits.masked_fill(~g, float("-inf")), 1)
    ).mean()


def successor_values_grad(net, s, perms, mask) -> tuple[torch.Tensor, torch.Tensor]:
    """Like train.successor_values but keeps gradients: (succ (B, M, n), V(s o g) (B, M), +inf on
    padding, solved successors pinned to 0)."""
    succ = successors(s, perms)
    b, g = mask.nonzero(as_tuple=True)
    x = succ[b, g]
    v_real = net(x, perms[b], mask[b]).float()
    v_real = torch.where(
        (x == torch.arange(s.shape[1], device=s.device)).all(1),
        torch.zeros_like(v_real),
        v_real,
    )
    v = torch.zeros(mask.shape, device=s.device).index_put((b, g), v_real)
    return succ, v.masked_fill(~mask, float("inf"))


def rank_rows(B: int, n_scr: int, k: int, device) -> torch.Tensor:
    """Deterministic parent rows for the ranking loss: the first k/2 scrambles and the first k/2
    uniform states of the batch (no extra random draws, so batches match the MSE arms)."""
    h = k // 2
    return torch.cat(
        [torch.arange(min(h, n_scr)), n_scr + torch.arange(min(k - h, B - n_scr))]
    ).to(device)


# ----- diagnostics ----------------------------------------------------------------------------


def shell_starts(tables, per_shell, gen, max_d=None):
    """Uniform samples (without replacement) from each exact-distance shell d >= 1 of each set.
    Returns (set index (S,), rank (S,), distance (S,)) on tables' device."""
    idx, ranks, ds = [], [], []
    for i in range(len(tables)):
        t = tables[i]
        for d in range(
            1, int(t.max()) + 1 if max_d is None else min(int(t.max()), max_d) + 1
        ):
            r = (t == d).nonzero().squeeze(1)
            pick = r[
                torch.randperm(len(r), generator=gen, device="cpu")[:per_shell].to(
                    r.device
                )
            ]
            idx.append(torch.full_like(pick, i))
            ranks.append(pick)
            ds.append(torch.full_like(pick, d))
    return torch.cat(idx), torch.cat(ranks), torch.cat(ds)


@torch.no_grad()
def state_diagnostics(net, perms, mask, tables, all_states, per_shell, gen) -> dict:
    """V statistics and greedy step accuracy at each exact distance d."""
    si, r, d = shell_starts(tables, per_shell, gen)
    s, sp, sm = all_states[r], perms[si], mask[si]
    v = torch.cat(
        [
            value_of(net, s[i : i + 8192], sp[i : i + 8192], sm[i : i + 8192]).float()
            for i in range(0, len(s), 8192)
        ]
    )
    succ, vs = [], []
    for i in range(0, len(s), 8192):
        a, b = successor_values(
            net, s[i : i + 8192], sp[i : i + 8192], sm[i : i + 8192]
        )
        if hasattr(net, "q_values"):  # rank moves by Q(s, g) instead of V(s o g)
            b = net.q_values(s[i : i + 8192], sp[i : i + 8192], sm[i : i + 8192])
        succ.append(a)
        vs.append(b)
    succ, vs = torch.cat(succ), torch.cat(vs)
    d_succ = tables[si.unsqueeze(1).expand_as(sm), rank_t(succ)].long()
    pick = d_succ.gather(1, vs.argmin(1, keepdim=True)).squeeze(1)
    good = pick == d - 1
    out = {}
    for k in range(1, int(d.max()) + 1):
        sel = d == k
        if sel.sum() < 5:
            continue
        e = v[sel] - k
        out[k] = {
            "count": int(sel.sum()),
            "V_mean": float(v[sel].mean()),
            "V_std": float(v[sel].std()),
            "bias": float(e.mean()),
            "mae": float(e.abs().mean()),
            "step_acc": float(good[sel].float().mean()),
        }
    return out


@torch.no_grad()
def search_diagnostics(
    net,
    perms,
    mask,
    tables,
    all_states,
    widths,
    per_shell,
    uniform_per_set,
    gen,
    log=print,
) -> dict:
    """Beam search (value-scored) from shell starts and from uniform starts, same budgets for every arm."""
    n = perms.shape[2]
    si, r, d = shell_starts(tables, per_shell, gen)
    P = len(tables)
    ui = torch.arange(P, device=tables.device).repeat_interleave(uniform_per_set)
    us = torch.stack([torch.randperm(n, generator=gen) for _ in range(len(ui))]).to(
        tables.device
    )
    ud = tables[ui, rank_t(us)].long()
    starts = torch.cat([all_states[r], us])
    idx = torch.cat([si, ui])
    dist = torch.cat([d, ud])
    shell = torch.cat(
        [torch.ones_like(d, dtype=torch.bool), torch.zeros_like(ud, dtype=torch.bool)]
    )
    max_depth = 2 * int(tables.max())
    out = {
        "max_depth": max_depth,
        "uniform_true_distance_mean": float(ud.float().mean()),
        "widths": {},
    }
    for W in widths:
        t = time.time()
        L, N = beam(
            net,
            starts,
            perms[idx],
            mask[idx],
            W,
            max_depth,
            "q" if hasattr(net, "q_values") else "value",
        )
        ok = L >= 0
        by_d = {}
        for k in range(1, int(d.max()) + 1):
            sel = shell & (dist == k)
            if sel.sum() >= 5:
                by_d[k] = {
                    "count": int(sel.sum()),
                    "solved": float(ok[sel].float().mean()),
                }
        u, uok = ~shell, ok & ~shell
        row = {
            "by_distance": by_d,
            "uniform_solved": float(uok[u].float().mean()),
            "uniform_optimal": float((L[u] == dist[u]).float().mean()),
            "uniform_excess": float((L[uok] - dist[uok]).float().mean())
            if uok.any()
            else None,
            "uniform_nodes": float(N[u].float().mean()),
            "seconds": time.time() - t,
        }
        out["widths"][W] = row
        log(
            f"  beam {W:4d}: uniform solved {row['uniform_solved']:.3f} optimal {row['uniform_optimal']:.3f} "
            f"excess {row['uniform_excess']} nodes {row['uniform_nodes']:.0f} ({row['seconds']:.0f}s)"
        )
    return out


# ----- one arm ----------------------------------------------------------------------------------


def run_arm(
    arm: str,
    pool: list,
    n_test: int,
    steps: int,
    settings: dict | None = None,
    device=None,
    log=print,
    progress=None,
) -> dict:
    """Train one arm on pool[n_test:] and evaluate on pool[:n_test] (unseen) and a few seen sets."""
    cfg = {**SETTINGS, **ARM_SETTINGS.get(arm, {}), **(settings or {})}
    kind, mode = ARMS[arm]
    loss_kind = ARM_LOSS.get(arm, "mse")
    steps = steps * ARM_STEP_MULT.get(arm, 1)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    t_all = time.time()
    n = len(pool[0][0])
    test_sets, train_sets = pool[:n_test], pool[n_test:]
    perms_tr, mask_tr = pad(train_sets, n, device)
    perms_te, mask_te = pad(test_sets, n, device)
    M = max(perms_tr.shape[1], perms_te.shape[1])
    perms_tr, mask_tr, perms_te, mask_te = _widen(perms_tr, mask_tr, M, n) + _widen(
        perms_te, mask_te, M, n
    )
    scr_max = torch.as_tensor(
        [min(cfg["scramble_cap"], 2 * est_diameter(n, len(s))) for s in train_sets],
        device=device,
    )

    t = time.time()
    tab_te = build_tables(perms_te, mask_te, cfg["table_chunk"])
    seen = slice(0, cfg["n_seen"])
    tab_tr = (
        build_tables(perms_tr, mask_tr, cfg["table_chunk"])
        if mode == "exact"
        else build_tables(perms_tr[seen], mask_tr[seen], cfg["table_chunk"])
    )
    table_seconds = time.time() - t
    log(
        f"[{arm}] tables built in {table_seconds:.0f}s ({len(tab_tr)} train, {len(tab_te)} test)"
    )
    all_states = torch.as_tensor(unrank(np.arange(factorial(n)), n), device=device)

    ce_info = None
    if loss_kind == "ce":
        if mode != "exact":
            raise ValueError("classification arms need exact labels")
        K = int(cfg["num_classes"] or int(tab_tr.max()) + 1)
        hist = sum(
            torch.bincount(
                tab_tr[i : i + 256].flatten().long().clamp(max=K - 1), minlength=K
            )
            for i in range(0, len(tab_tr), 256)
        )  # chunked: the full table as int64 would not fit
        ce_info = {
            "num_classes": K,
            "train_max_distance": int(tab_tr.max()),
            "test_max_distance": int(tab_te.max()),
            "train_class_freq": (hist.float() / hist.sum()).tolist(),
        }
        log(
            f"[{arm}] {K} classes (train max distance {ce_info['train_max_distance']}, test {ce_info['test_max_distance']})"
        )
    K_net = ce_info["num_classes"] if ce_info else None

    torch.manual_seed(cfg["seed"])
    gen = torch.Generator(device=device).manual_seed(cfg["seed"] + 1)
    net = make_net(kind, cfg["adv_hidden"], n, K_net, cfg["ce_decode"]).to(device)
    pool_info = None
    if not kind.startswith("fourier"):
        target = copy.deepcopy(net).eval()
    else:  # share one set of operator tables between the online and target networks
        t = time.time()
        pool_tables = attach_pool(
            net, torch.cat([perms_tr, perms_te]), torch.cat([mask_tr, mask_te])
        )
        pool_info = {"seconds": time.time() - t, "bytes": pool_tables.bytes}
        log(
            f"[{arm}] operator tables for {len(pool)} sets in {pool_info['seconds']:.0f}s ({pool_tables.bytes / 2**30:.1f} GiB)"
        )
        target = (
            make_net(kind, cfg["adv_hidden"], n, K_net, cfg["ce_decode"])
            .to(device)
            .eval()
        )
        target.load_state_dict(net.state_dict())
        target.pool = pool_tables
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    B = cfg["batch"]
    n_scr = B - int(B * cfg["uniform_frac"])
    history, losses, rlosses, gfrac, t0 = [], [], [], [], time.time()
    ce_acc, ce_mae = [], []
    rows = rank_rows(B, n_scr, cfg["rank_parents"], device)
    start = (
        progress.restore(net, target, opt, gen, history) if progress is not None else 0
    )
    for step in range(start, steps):
        if progress is not None:
            progress.boundary(step)
        if step % cfg["target_every"] == 0:
            target.load_state_dict(net.state_dict())
        p = torch.randint(len(train_sets), (B,), device=device, generator=gen)
        perms, mask = perms_tr[p], mask_tr[p]
        lengths = (
            torch.rand(n_scr, device=device, generator=gen) * (scr_max[p[:n_scr]] + 1)
        ).long()
        s = torch.cat(
            [
                scramble(perms[:n_scr], mask[:n_scr], lengths, gen),
                torch.argsort(
                    torch.rand(B - n_scr, n, device=device, generator=gen), 1
                ),
            ]
        )
        exact = tab_tr[p, rank_t(s)] if mode == "exact" else None
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            y = targets(mode, net, target, s, perms, mask, exact)
        if loss_kind == "mse":
            loss = F.mse_loss(net(s, perms, mask).float(), y.float())
            lrank = None
        elif loss_kind == "ce":
            logits = net.logits(s, perms, mask).float()
            label = y.long().clamp(0, K_net - 1)
            if cfg["ce_sigma"] > 0:
                loss = (
                    -(
                        soft_class_targets(y, K_net, cfg["ce_sigma"])
                        * logits.log_softmax(-1)
                    )
                    .sum(-1)
                    .mean()
                )
            else:
                loss = F.cross_entropy(logits, label)
            lrank = None
            with torch.no_grad():
                ce_acc.append((logits.argmax(-1) == label).float().mean().item())
                ce_mae.append(
                    (net.decode_logits(logits) - y.float()).abs().mean().item()
                )
        else:
            sr, pr, mr = s[rows], perms[rows], mask[rows]
            if mode == "exact":
                d_succ = tab_tr[
                    p[rows].unsqueeze(1).expand_as(mr), rank_t(successors(sr, pr))
                ]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    good = good_moves(mode, target, sr, pr, mr, exact[rows], d_succ)
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    good = good_moves(mode, target, sr, pr, mr, slack=cfg["vi_slack"])
            if loss_kind == "rank":
                v = net(s, perms, mask).float()
                _, scores = successor_values_grad(net, sr, pr, mr)
            else:
                v, scores = net.v_and_adv(s, perms, mask, rows)
                v = v.float()
            loss = F.mse_loss(v, y.float())
            lrank = set_cross_entropy(scores, good, cfg["rank_temp"])
            gfrac.append(
                (good.sum() / mr[good.any(1)].sum().clamp(min=1)).item()
            )  # share of moves marked good
            loss = loss + cfg["rank_weight"] * lrank
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(
            (loss - cfg["rank_weight"] * lrank).item()
            if lrank is not None
            else loss.item()
        )
        if lrank is not None:
            rlosses.append(lrank.item())
        if (step + 1) % cfg["log_every"] == 0 or step + 1 == steps:
            row = {
                "step": step + 1,
                "loss": float(np.mean(losses)),
                "minutes": (time.time() - t0) / 60,
            }
            if rlosses:
                row["rank_loss"], row["good_frac"] = (
                    float(np.mean(rlosses)),
                    float(np.mean(gfrac)),
                )
            if ce_acc:
                row["class_acc"], row["value_mae"] = (
                    float(np.mean(ce_acc)),
                    float(np.mean(ce_mae)),
                )
            history.append(row)
            losses, rlosses, gfrac, ce_acc, ce_mae = [], [], [], [], []
            log(
                f"[{arm}] step {row['step']:5d}  loss {row['loss']:.4f}  rank {row.get('rank_loss')}  good {row.get('good_frac')}  "
                f"acc {row.get('class_acc')}  mae {row.get('value_mae')}  {row['minutes']:.1f} min"
            )
    if progress is not None:
        progress.boundary(steps, final=True)
    train_seconds = time.time() - t0

    net.eval()
    g = torch.Generator(device="cpu").manual_seed(
        4321
    )  # same evaluation states for every arm
    log(f"[{arm}] diagnostics")
    unseen = {
        "states": state_diagnostics(
            net, perms_te, mask_te, tab_te, all_states, cfg["per_shell_state"], g
        ),
        "search": search_diagnostics(
            net,
            perms_te,
            mask_te,
            tab_te,
            all_states,
            cfg["widths"],
            cfg["per_shell_search"],
            cfg["uniform_per_set"],
            g,
            log,
        ),
    }
    seen_out = {
        "states": state_diagnostics(
            net,
            perms_tr[seen],
            mask_tr[seen],
            tab_tr[seen],
            all_states,
            cfg["per_shell_state"],
            g,
        ),
        "search": search_diagnostics(
            net,
            perms_tr[seen],
            mask_tr[seen],
            tab_tr[seen],
            all_states,
            cfg["seen_widths"],
            cfg["per_shell_search"],
            cfg["uniform_per_set"],
            g,
            log,
        ),
    }
    buf = io.BytesIO()
    torch.save(net.state_dict(), buf)
    out = {
        "arm": arm,
        "kind": kind,
        "target": mode,
        "loss": loss_kind,
        "steps": steps,
        "settings": {k: v for k, v in cfg.items()},
        "params": sum(x.numel() for x in net.parameters()),
        "n": n,
        "train_sets": len(train_sets),
        "test_sets": n_test,
        "table_seconds": table_seconds,
        "train_seconds": train_seconds,
        "total_seconds": time.time() - t_all,
        "history": history,
        "unseen": unseen,
        "seen": seen_out,
        "weights": buf.getvalue(),
    }
    if pool_info is not None:
        out["fourier_pool"] = pool_info
    if (
        ce_info is not None
    ):  # step accuracy etc. under other decodings of the same weights (no search)
        ce_info["decode"] = cfg["ce_decode"]
        ce_info["unseen_states_by_decode"] = {}
        for dec in cfg["ce_extra_decodes"]:
            net.decode = dec
            ce_info["unseen_states_by_decode"][dec] = state_diagnostics(
                net,
                perms_te,
                mask_te,
                tab_te,
                all_states,
                cfg["per_shell_state"],
                torch.Generator(device="cpu").manual_seed(4321),
            )
        net.decode = cfg["ce_decode"]
        out["classification"] = ce_info
    if hasattr(
        net, "film"
    ):  # how much FiLM is used: gamma/beta spread over the unseen and seen sets
        out["film_stats"] = film_stats(net, perms_te, perms_tr[seen])
    return out


@torch.no_grad()
def film_stats(net, perms_unseen, perms_seen) -> dict:
    """Per modulation point: mean |gamma - 1|, mean over units of gamma's std across move sets, and the
    same for beta (for the unseen sets, and the seen ones)."""
    names = ("phi1", "phi2", "tok", "out_hidden")
    out = {}
    for split, pr in (("unseen", perms_unseen), ("seen", perms_seen)):
        rows = {}
        for name, (g, b) in zip(names, net.film(net.pool.index(pr))):
            g, b = g.float(), b.float()
            rows[name] = {
                "gamma_dev": float((g - 1).abs().mean()),
                "gamma_std_across_sets": float(g.std(0).mean()),
                "beta_abs": float(b.abs().mean()),
                "beta_std_across_sets": float(b.std(0).mean()),
            }
        out[split] = rows
    return out


def _widen(perms, mask, M, n):
    """Pad (P, m, n) / (P, m) up to M move slots with identity / False."""
    P, m, _ = perms.shape
    if m == M:
        return perms, mask
    ident = torch.arange(n, device=perms.device).expand(P, M - m, n)
    return torch.cat([perms, ident], 1), torch.cat(
        [mask, torch.zeros(P, M - m, dtype=torch.bool, device=mask.device)], 1
    )
