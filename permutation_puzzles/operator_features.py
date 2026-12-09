"""Single-piece and pair random-walk features and learned readouts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_KS = (1, 2, 3, 4, 6, 8, 12, 16)
INF_DIST = 30000  # sentinel for 'unreachable' in the int16 distance tables


# --------------------------------------------------------------------------- utils
def perm_sign(perms: torch.Tensor) -> torch.Tensor:
    """Parity (+1 / -1) of permutations of shape (..., n), by inversion count."""
    n = perms.shape[-1]
    a = perms.unsqueeze(-1)  # (..., n, 1)  value at i
    b = perms.unsqueeze(-2)  # (..., 1, n)  value at j
    upper = torch.ones(n, n, dtype=torch.bool, device=perms.device).triu(1)
    inv = ((a > b) & upper).sum(dim=(-1, -2))
    return 1.0 - 2.0 * (inv % 2).to(torch.get_default_dtype())


def _powers(A: torch.Tensor, ks: Sequence[int]) -> torch.Tensor:
    """A: (U, N, N) -> (U, T, N, N) with A^k for k in ks (binary exponentiation)."""
    sq = {1: A}
    p = 1
    while 2 * p <= max(ks):
        sq[2 * p] = sq[p] @ sq[p]
        p *= 2
    out = []
    for k in ks:
        acc, bit = None, 1
        while bit <= k:
            if k & bit:
                acc = sq[bit] if acc is None else acc @ sq[bit]
            bit *= 2
        out.append(acc)
    return torch.stack(out, dim=1)


def _tropical(nxt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """All-pairs shortest path lengths on a tuple graph.

    nxt : (U, M, N) long, nxt[u, g, x] = node reached from x by move g
    mask: (U, M) bool
    returns D: (U, N, N) int16 with D[u, y, x] = fewest moves carrying x to y
    (target first, like the K tables); unreachable = INF_DIST.
    """
    U, M, N = nxt.shape
    D = torch.full((U, N, N), INF_DIST, dtype=torch.int16, device=nxt.device)
    ar = torch.arange(N, device=nxt.device)
    D[:, ar, ar] = 0
    for _ in range(N):
        best = D
        for g in range(M):
            cand = D.gather(2, nxt[:, g, None, :].expand(U, N, N))
            cand = torch.where(cand < INF_DIST, cand + 1, cand)
            cand = torch.where(
                mask[:, g, None, None], cand, torch.full_like(cand, INF_DIST)
            )
            best = torch.minimum(best, cand)
        if torch.equal(best, D):
            break
        D = best
    return D


def unique_move_sets(perms: torch.Tensor, mask: torch.Tensor):
    """Canonicalise and deduplicate move sets.

    Each set's real moves are sorted lexicographically, repeated moves inside a set are
    dropped (a duplicate move does not change the puzzle), and identical sets in the batch
    are merged.  Returns (perms_u (U, M, n), mask_u (U, M), inverse (B,)) with
    set b == unique set inverse[b].
    """
    B, M, n = perms.shape
    key = torch.where(
        mask[..., None], perms, torch.full_like(perms, n)
    )  # padding sorts last
    order = torch.arange(M, device=perms.device).expand(B, M)
    for c in range(n - 1, -1, -1):  # LSD radix, stable sorts
        col = key.gather(1, order[..., None].expand(B, M, n))[..., c]
        order = order.gather(1, col.argsort(dim=1, stable=True))
    key = key.gather(1, order[..., None].expand(B, M, n))
    dup = torch.zeros(B, M, dtype=torch.bool, device=perms.device)
    dup[:, 1:] = (key[:, 1:] == key[:, :-1]).all(-1)
    key = torch.where(dup[..., None], torch.full_like(key, n), key)
    # dropping duplicates can leave padding in the middle: push it to the end again
    order = (key[..., 0] == n).to(torch.int8).argsort(dim=1, stable=True)
    key = key.gather(1, order[..., None].expand(B, M, n))
    uniq, inverse = torch.unique(key.reshape(B, M * n), dim=0, return_inverse=True)
    uniq = uniq.view(-1, M, n)
    mask_u = uniq[..., 0] < n
    perms_u = torch.where(
        mask_u[..., None], uniq, torch.arange(n, device=perms.device).expand_as(uniq)
    )
    return perms_u, mask_u, inverse


def mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


# ---------------------------------------------------------------------------- bank
@dataclass
class Tables:
    """Move-set-only quantities; one entry along U per move set."""

    n: int
    ks: tuple
    k1: torch.Tensor  # (U, T, n, n)
    k1s: Optional[torch.Tensor]  # (U, T, n, n)       sign-twisted
    k2: Optional[torch.Tensor]  # (U, T, n*n, n*n)
    k2s: Optional[torch.Tensor]  # (U, T, n*n, n*n)   sign-twisted
    d1: Optional[torch.Tensor]  # (U, n, n) int16    min-plus closure, order 1
    d2: Optional[torch.Tensor]  # (U, n*n, n*n) int16 min-plus closure, order 2
    glob: torch.Tensor  # (U, G_sigma)

    def to(self, *a, **kw):
        f = lambda x: None if x is None else x.to(*a, **kw)
        return Tables(
            self.n,
            self.ks,
            f(self.k1),
            f(self.k1s),
            f(self.k2),
            f(self.k2s),
            f(self.d1),
            f(self.d2),
            f(self.glob),
        )


class OperatorBank(nn.Module):
    """Parameter-free.  Maps a batch of move sets to band-limited operator tables."""

    def __init__(
        self,
        ks: Sequence[int] = DEFAULT_KS,
        order: int = 2,
        sign: bool = True,
        distances: bool = False,
    ):
        super().__init__()
        assert order in (1, 2)
        self.ks, self.order, self.sign, self.distances = (
            tuple(ks),
            order,
            sign,
            distances,
        )

    @property
    def glob_dim(self) -> int:
        return 3 + len(self.ks)

    @torch.no_grad()
    def forward(self, perms: torch.Tensor, mask: torch.Tensor) -> Tables:
        # exact zeros in the tables carry reachability: never run this under low-precision autocast
        with torch.autocast(device_type=perms.device.type, enabled=False):
            return self._tables(perms, mask)

    def _tables(self, perms: torch.Tensor, mask: torch.Tensor) -> Tables:
        U, M, n = perms.shape
        dt = torch.get_default_dtype()
        m = mask.sum(1).clamp(min=1).to(dt)  # (U,)
        w = mask.to(dt) / m[:, None]  # (U, M)
        sg = perm_sign(perms)  # (U, M)
        P = F.one_hot(perms, n).to(dt)  # (U, M, n, n)  [p, q] = [g[p]==q]
        A = torch.einsum("um,umpq->upq", w, P)
        k1 = _powers(A, self.ks)
        k1s = (
            _powers(torch.einsum("um,umpq->upq", w * sg, P), self.ks)
            if self.sign
            else None
        )

        k2 = k2s = None
        if self.order >= 2:
            N = n * n
            rows = torch.arange(N, device=perms.device)
            cols = (perms[:, :, :, None] * n + perms[:, :, None, :]).reshape(U, M, N)
            flat = (rows[None, None, :] * N + cols).reshape(U, M * N)

            def build(weights):
                out = torch.zeros(U, N * N, dtype=dt, device=perms.device)
                out.scatter_add_(
                    1, flat, weights[:, :, None].expand(U, M, N).reshape(U, M * N)
                )
                return out.view(U, N, N)

            k2 = _powers(build(w), self.ks)
            k2s = _powers(build(w * sg), self.ks) if self.sign else None

        d1 = d2 = None
        if self.distances:
            ginv = torch.argsort(perms, dim=-1)  # a piece at j moves to ginv[j]
            d1 = _tropical(ginv, mask)
            if self.order >= 2:
                nxt2 = (ginv[:, :, :, None] * n + ginv[:, :, None, :]).reshape(
                    U, M, n * n
                )
                d2 = _tropical(nxt2, mask)

        ret = torch.diagonal(k1, dim1=-2, dim2=-1)  # (U, T, n) return probabilities
        frac_even = (w * (sg > 0).to(dt)).sum(1)
        glob = torch.cat(
            [
                torch.full((U, 1), math.log(n), dtype=dt, device=perms.device),
                torch.log(m)[:, None],
                frac_even[:, None],
                torch.log1p(n * ret).mean(-1),  # (U, T)
            ],
            dim=1,
        )
        return Tables(n, self.ks, k1, k1s, k2, k2s, d1, d2, glob)


# ------------------------------------------------------------------------ features
class FeatureSpec:
    def __init__(self, T: int, order: int, sign: bool, cross: bool, distances: bool):
        self.T, self.order, self.sign, self.cross, self.distances = (
            T,
            order,
            sign,
            cross,
            distances,
        )
        self.piece = 1 + 2 * T + (T if sign else 0) + 2 * T + (2 if distances else 0)
        self.pair = 0
        if order >= 2:
            self.pair = 2 + 2 * T + (T if sign else 0) + 2 * T
            self.pair += (8 * T if cross else 0) + (3 if distances else 0)
        elif cross:
            self.pair = 2 + 8 * T
        self.glob = 3 + T + (1 if sign else 0)


def _dist_feats(d: torch.Tensor) -> list:
    """int distances -> [min(d,32)/16, unreachable flag]."""
    unreach = d >= INF_DIST
    dd = torch.where(unreach, torch.zeros_like(d), d).to(torch.get_default_dtype())
    return [dd.clamp(max=32.0) / 16.0, unreach.to(torch.get_default_dtype())]


def gather_features(
    states: torch.Tensor, tb: Tables, idx: torch.Tensor, spec: FeatureSpec
):
    """Per-state gathers from move-set tables.

    returns piece (B, n, F1), pair (B, n, n, F2) or None, glob (B, G)
    All tensors are equivariant under simultaneous relabelling of positions and pieces.
    """
    B, n = states.shape
    dev = states.device
    dt = torch.get_default_dtype()
    T = len(tb.ks)
    s = states
    ar = torch.arange(n, device=dev)
    bi = idx[:, None, None]  # (B,1,1)
    ti = torch.arange(T, device=dev)[None, :, None]  # (1,T,1)
    tiny = 1e-30
    sgn_s = perm_sign(s) if spec.sign else None  # (B,)

    # ---- order 1: piece at j -> its home s[j]
    a = tb.k1[bi, ti, s[:, None, :], ar[None, None, :]]  # (B, T, n)
    feats = [
        (s == ar).to(dt)[:, :, None],
        torch.log1p(n * a).transpose(1, 2),
        (a > 0).to(dt).transpose(1, 2),
    ]
    if spec.sign:
        a_s = tb.k1s[bi, ti, s[:, None, :], ar[None, None, :]]
        rho = torch.where(a > 0, a_s / a.clamp(min=tiny), torch.zeros_like(a)).clamp(
            -1, 1
        )
        feats.append((sgn_s[:, None, None] * rho).transpose(1, 2))
    ret = torch.diagonal(tb.k1, dim1=-2, dim2=-1)[idx]  # (B, T, n)
    feats.append(torch.log1p(n * ret).transpose(1, 2))  # position j
    feats.append(
        torch.log1p(n * ret.gather(2, s[:, None, :].expand(B, T, n))).transpose(1, 2)
    )  # home s[j]
    if spec.distances:
        d = tb.d1[idx[:, None], s, ar[None, :]]  # (B, n): j -> s[j]
        feats += [x[:, :, None] for x in _dist_feats(d)]
    piece = torch.cat(feats, dim=-1)

    # ---- pairs (j, j')
    pair = None
    if spec.pair:
        sj, sk = s[:, :, None], s[:, None, :]  # (B,n,1), (B,1,n)
        J, Kq = ar[None, :, None], ar[None, None, :]
        pf = [
            (sj == Kq).to(dt)[..., None],
            (sk == J).to(dt)[..., None],
        ]  # [s[j]==j'], [s[j']==j]
        bi4, ti4 = (
            idx[:, None, None, None],
            torch.arange(T, device=dev)[None, :, None, None],
        )
        if spec.order >= 2:
            scale = float(n * (n - 1))
            col = (J * n + Kq).expand(B, n, n)[:, None]  # (B,1,n,n)
            row_b = (sj * n + sk)[:, None]  # both home
            row_c = (sk * n + sj)[:, None]  # swapped homes
            b = tb.k2[bi4, ti4, row_b, col]  # (B,T,n,n)
            c = tb.k2[bi4, ti4, row_c, col]
            last = lambda x: x.permute(0, 2, 3, 1)
            pf += [last(torch.log1p(scale * b)), last((b > 0).to(dt))]
            if spec.sign:
                b_s = tb.k2s[bi4, ti4, row_b, col]
                rho2 = torch.where(
                    b > 0, b_s / b.clamp(min=tiny), torch.zeros_like(b)
                ).clamp(-1, 1)
                pf.append(last(sgn_s[:, None, None, None] * rho2))
            pf += [last(torch.log1p(scale * c)), last((c > 0).to(dt))]
            if spec.distances:
                d2 = tb.d2[idx[:, None, None], row_b[:, 0], col[:, 0]]  # (B,n,n)
                d1 = tb.d1[idx[:, None], s, ar[None, :]]  # (B,n)
                dmax = torch.maximum(d1[:, :, None], d1[:, None, :])
                extra = torch.where(
                    d2 >= INF_DIST, torch.zeros_like(d2), d2 - dmax
                ).clamp(min=0)
                pf += [x[..., None] for x in _dist_feats(d2)]
                pf.append((extra.to(dt) / 8.0)[..., None])
        if spec.cross:
            # order-1 relations between the two positions / the two homes
            k1 = tb.k1
            e1 = k1[bi4, ti4, Kq[:, None], J[:, None]]  # piece at j  -> position j'
            e2 = k1[bi4, ti4, J[:, None], Kq[:, None]]  # piece at j' -> position j
            e3 = k1[
                bi4, ti4, sk[:, None], J[:, None]
            ]  # piece at j  -> home of piece at j'
            e4 = k1[
                bi4, ti4, sj[:, None], Kq[:, None]
            ]  # piece at j' -> home of piece at j
            for e in (e1, e2, e3, e4):
                e = e.expand(B, T, n, n).permute(0, 2, 3, 1)
                pf += [torch.log1p(n * e), (e > 0).to(dt)]
        pair = torch.cat([x.expand(B, n, n, x.shape[-1]) for x in pf], dim=-1)

    g = [tb.glob[idx]]
    if spec.sign:
        g.append(sgn_s[:, None])
    return piece, pair, torch.cat(g, dim=1)


# -------------------------------------------------------------------------- models
class _Base(nn.Module):
    def _setup(self, ks, order, sign, cross, distances):
        self.bank = OperatorBank(ks, order, sign, distances)
        self.spec = FeatureSpec(len(ks), order, sign, cross, distances)

    @torch.no_grad()
    def encode_moves(self, perms: torch.Tensor, mask: torch.Tensor) -> Tables:
        return self.bank(perms, mask)

    bank_chunk = 256  # distinct move sets processed at a time (bounds table memory)

    def forward(self, states, perms, mask):
        """Drop-in RelNet call.  The bank runs once per distinct move set in the batch, so
        flattened (parent + successors) batches that repeat a move set pay for it once.
        Distinct move sets are processed bank_chunk at a time to bound table memory."""
        perms_u, mask_u, inverse = unique_move_sets(perms, mask)
        U = perms_u.shape[0]
        if U <= self.bank_chunk:
            return self.value(states, self.encode_moves(perms_u, mask_u), inverse)
        order = torch.argsort(inverse)
        bounds = torch.searchsorted(
            inverse[order],
            torch.arange(0, U + self.bank_chunk, self.bank_chunk, device=states.device),
        )
        parts = []
        for c, start in enumerate(range(0, U, self.bank_chunk)):
            rows = order[bounds[c] : bounds[c + 1]]
            tables = self.encode_moves(
                perms_u[start : start + self.bank_chunk],
                mask_u[start : start + self.bank_chunk],
            )
            parts.append(self.value(states[rows], tables, inverse[rows] - start))
        out = torch.cat(parts)
        return out[torch.argsort(order)]

    def features(self, states, tables, idx):
        with torch.autocast(device_type=states.device.type, enabled=False):
            return gather_features(states, tables, idx, self.spec)


class FourierNet(_Base):
    """Architecture A.  Pan-Kondor value function with move-set-conditioned coefficients.

    readout="linear": V = mean_j w1(x_j) + mean_{j != j'} w2(y_jj') + c(glob).  For a fixed
        move set this is linear in the order-<=2 Fourier features of the state.
    readout="sets" (default): pairs -> pieces -> global set network on the same gathers.
    """

    def __init__(
        self,
        d: int = 128,
        d_pair: int = 64,
        ks: Sequence[int] = DEFAULT_KS,
        order: int = 2,
        sign: bool = True,
        cross: bool = True,
        distances: bool = False,
        readout: str = "sets",
    ):
        super().__init__()
        self._setup(ks, order, sign, cross, distances)
        sp, self.readout = self.spec, readout
        if readout == "linear":
            self.w1 = mlp(sp.piece, d, 1)
            self.w2 = mlp(sp.pair, d_pair, 1) if sp.pair else None
            self.c = mlp(sp.glob, d_pair, 1)
        else:
            self.phi1 = mlp(sp.piece, d, d)
            self.phi2 = mlp(sp.pair, d_pair, d_pair) if sp.pair else None
            self.tok = mlp(d + (2 * d_pair if sp.pair else 0), d, d)
            self.ln = nn.LayerNorm(d)
            self.out = mlp(2 * d + sp.glob, 2 * d, 1)

    def value(self, states, tables, idx):
        piece, pair, glob = self.features(states, tables, idx)
        B, n = states.shape
        off = ~torch.eye(n, dtype=torch.bool, device=states.device)
        if self.readout == "linear":
            v = self.w1(piece).mean(1).squeeze(-1) + self.c(glob).squeeze(-1)
            if pair is not None:
                v = v + (self.w2(pair).squeeze(-1) * off).sum((1, 2)) / (n * (n - 1))
            return v
        t = self.phi1(piece)
        if pair is not None:
            p = self.phi2(pair)  # (B,n,n,d_pair)
            p_mean = (p * off[None, :, :, None]).sum(2) / (n - 1)
            p_max = p.masked_fill(~off[None, :, :, None], float("-inf")).amax(2)
            t = torch.cat([t, p_mean, p_max], dim=-1)
        t = self.ln(self.tok(t))
        z = torch.cat([t.mean(1), t.amax(1), glob], dim=-1)
        return self.out(z).squeeze(-1)


class _AttnLayer(nn.Module):
    """RelNet's position branch: relation-aware attention (bias + value) and feed-forward."""

    def __init__(self, d: int, P: int, H: int):
        super().__init__()
        self.H = H
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.pair_bias = nn.Linear(P, H)
        self.pair_val = nn.Linear(P, d)
        self.o = nn.Linear(d, d)
        self.ff = mlp(d, 2 * d, d)

    def forward(self, h, x):
        B, n, d = h.shape
        H = self.H
        q, k, v = self.qkv(self.ln1(h)).view(B, n, 3, H, d // H).unbind(2)  # (B,n,H,dh)
        e = torch.einsum("bphc,bqhc->bhpq", q, k) / math.sqrt(d // H)
        e = e + self.pair_bias(x).permute(0, 3, 1, 2)
        alpha = e.softmax(-1)  # (B,H,p,q)
        pv = self.pair_val(x).view(B, n, n, H, d // H)
        z = torch.einsum("bhpq,bqhc->bphc", alpha, v) + torch.einsum(
            "bhpq,bpqhc->bphc", alpha, pv
        )
        h = h + self.o(z.reshape(B, n, d))
        return h + self.ff(self.ln2(h))


class SpectralRelNet(_Base):
    """Architecture B.  Fourier tables as position and pair features of a relation-aware
    Transformer.  No move tokens: the move set reaches the trunk only through the tables."""

    def __init__(
        self,
        d: int = 128,
        P: int = 32,
        H: int = 4,
        L: int = 4,
        ks: Sequence[int] = DEFAULT_KS,
        order: int = 2,
        sign: bool = True,
        cross: bool = True,
        distances: bool = True,
    ):
        super().__init__()
        self._setup(ks, order, sign, cross, distances)
        sp = self.spec
        self.phi1 = mlp(sp.piece, d, d)
        self.pair_emb = nn.Embedding(8, P)
        self.phi2 = mlp(sp.pair, 2 * P, P) if sp.pair else None
        self.layers = nn.ModuleList([_AttnLayer(d, P, H) for _ in range(L)])
        self.ln = nn.LayerNorm(d)
        self.out = mlp(2 * d + sp.glob, 2 * d, 1)

    def value(self, states, tables, idx):
        piece, pair, glob = self.features(states, tables, idx)
        B, n = states.shape
        ar = torch.arange(n, device=states.device)
        eye = torch.eye(n, dtype=torch.bool, device=states.device)
        code = (
            4 * eye[None].long()
            + 2 * (states[:, :, None] == ar[None, None, :]).long()
            + (states[:, None, :] == ar[None, :, None]).long()
        )
        x = self.pair_emb(code)
        if self.phi2 is not None:
            x = x + self.phi2(pair) * (~eye)[None, :, :, None]
        h = self.phi1(piece)
        for layer in self.layers:
            h = layer(h, x)
        h = self.ln(h)
        z = torch.cat([h.mean(1), h.amax(1), glob], dim=-1)
        return self.out(z).squeeze(-1)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
