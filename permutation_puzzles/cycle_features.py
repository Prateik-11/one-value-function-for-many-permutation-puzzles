"""Single-cycle generator pools and cycle-structure features."""

from __future__ import annotations

from math import gcd

import numpy as np
import torch

from permutation_puzzles.inverse_moves import inverse_closed
from permutation_puzzles.move_sets import generates_all, key

PIECE_EXTRA, PAIR_EXTRA, GLOB_EXTRA = 23, 20, 5


# ----- pool -------------------------------------------------------------------------------------


def random_cycle(n: int, L: int, rng: np.random.Generator) -> np.ndarray:
    """One L-cycle on L random positions (p -> g[p] follows the cycle), identity elsewhere."""
    pos = rng.choice(n, size=L, replace=False)
    g = np.arange(n)
    g[pos] = np.roll(pos, -1)
    return g


def make_cycle_pool(
    n: int, count: int, seed: int, k_max: int = 4, k_min: int = 2
) -> list[list[list[int]]]:
    """`count` distinct move sets of k_min..k_max single cycles (length uniform in 2..n) that generate
    S_n, made inverse-closed. Same shape as exact_experiments.make_pool."""
    rng = np.random.default_rng(seed)
    seen, out = set(), []
    while len(out) < count:
        k = int(rng.integers(k_min, k_max + 1))
        perms = np.stack(
            [random_cycle(n, int(rng.integers(2, n + 1)), rng) for _ in range(k)]
        )
        if (
            len({tuple(p) for p in perms.tolist()}) < k
            or key(perms) in seen
            or not generates_all(perms)
        ):
            continue
        seen.add(key(perms))
        out.append(inverse_closed(perms.tolist()))
    return out


def cycle_type(g) -> list[int]:
    """Sorted lengths of the nontrivial cycles of g."""
    g, seen, out = list(g), set(), []
    for p in range(len(g)):
        if p in seen:
            continue
        L, q = 0, p
        while q not in seen:
            seen.add(q)
            q, L = g[q], L + 1
        if L > 1:
            out.append(L)
    return sorted(out)


def pool_stats(pool, diam_sets: int = 100, chunk: int = 2) -> dict:
    """Moves per set, cycles per move, cycle lengths, move orders, and exact diameters of the first
    `diam_sets` sets (the test sets)."""
    from math import lcm

    from permutation_puzzles.exact_experiments import build_tables, pad

    types = [cycle_type(g) for s in pool for g in s]
    out = {
        "sets": len(pool),
        "moves_per_set": np.bincount([len(s) for s in pool]).tolist(),
        "cycles_per_move": np.bincount([len(t) for t in types]).tolist(),
        "cycle_lengths": np.bincount([L for t in types for L in t]).tolist(),
        "move_order": {
            int(k): int(v)
            for k, v in zip(*np.unique([lcm(*t) for t in types], return_counts=True))
        },
        "max_order_per_set_mean": float(
            np.mean([max(lcm(*cycle_type(g)) for g in s) for s in pool])
        ),
    }
    if diam_sets:
        n = len(pool[0][0])
        perms, mask = pad(pool[:diam_sets], n, torch.device("cpu"))
        tab = build_tables(perms, mask, chunk)
        diam = tab.amax(1).long()
        out["test_diameters"] = np.bincount(diam.numpy()).tolist()
        out["test_diameter_mean"] = float(diam.float().mean())
        out["test_mean_distance"] = float(tab.float().mean())
    return out


# ----- cycle tables -----------------------------------------------------------------------------


class CycleTables:
    """Per move set u, move m, position p: cycle id (smallest position in the cycle), position along
    p -> g[p] from that start, cycle length; per move: order; per set: GLOB_EXTRA numbers. Same row
    order as the perms it was built from (so PoolTables.index works for it)."""

    def __init__(self, perms: torch.Tensor, mask: torch.Tensor):
        P, M, n = perms.shape
        g = perms.long()
        pw = [torch.arange(n, device=g.device).expand(P, M, n)]
        for _ in range(n):
            pw.append(g.gather(2, pw[-1]))  # g^t(p)
        pw = torch.stack(pw)  # (n + 1, P, M, n), pw[t][..., p] = g^t(p), t = 0..n
        ar = torch.arange(n, device=g.device)
        self.cid = pw[:n].amin(0)
        back = (pw[1:] == ar).float()  # first t >= 1 with g^t(p) = p
        self.clen = back.argmax(0) + 1
        at = torch.stack(
            [pw[t].gather(2, self.cid) == ar for t in range(n)]
        )  # g^t(start) = p
        self.cpos = at.float().argmax(0)
        order = torch.ones(P, M, dtype=torch.long, device=g.device)
        for p in range(n):
            order = torch.lcm(order, self.clen[:, :, p])
        self.order = order
        self.n, self.M = n, M
        mk = mask.float()
        cnt = mk.sum(1).clamp(min=1)
        lo = torch.log(order.float())
        is_start = (self.cid == ar) & (self.clen > 1)
        self.glob = torch.stack(
            [
                (lo * mk).sum(1) / cnt,
                lo.masked_fill(~mask, 0).amax(1),
                (is_start.sum(2).float() * mk).sum(1) / cnt / (n / 2),
                ((self.clen > 1).sum(2).float() * mk).sum(1) / cnt / n,
                self.clen.masked_fill(~mask[:, :, None], 0).amax((1, 2)).float() / n,
            ],
            1,
        )
        self.mask = mask
        self.crt = torch.as_tensor(crt_table(n), device=g.device)

    def to(self, device):
        for f in ("cid", "clen", "cpos", "order", "glob", "mask", "crt"):
            setattr(self, f, getattr(self, f).to(device))
        return self


def crt_table(n: int) -> np.ndarray:
    """T[L1, L2, k1, k2] = smallest |t| (t in Z) with t = k1 mod L1 and t = k2 mod L2, -1 if none."""
    T = np.full((n + 1,) * 4, -1, dtype=np.int64)
    for L1 in range(1, n + 1):
        for L2 in range(1, n + 1):
            m = L1 * L2 // gcd(L1, L2)
            t = np.arange(m)
            sym = np.minimum(t, m - t)
            k1, k2 = (
                t % L1,
                t % L2,
            )  # each compatible (k1, k2) pair appears once in [0, m)
            T[L1, L2, k1, k2] = sym
    return T


def _agg(x: torch.Tensor, mask: torch.Tensor) -> list[torch.Tensor]:
    """x (B, M, ...) over real moves (mask (B, M)): mean, max, min."""
    mk = mask.view(*mask.shape, *([1] * (x.dim() - 2)))
    cnt = mk.float().sum(1).clamp(min=1)
    return [
        (x * mk).sum(1) / cnt,
        x.masked_fill(~mk, float("-inf")).amax(1),
        x.masked_fill(~mk, float("inf")).amin(1),
    ]


def cycle_features(states: torch.Tensor, ct: CycleTables, idx: torch.Tensor):
    """Extra piece (B, n, PIECE_EXTRA), pair (B, n, n, PAIR_EXTRA), glob (B, GLOB_EXTRA) channels."""
    B, n = states.shape
    dt = torch.get_default_dtype()
    big = float(4 * n * n)
    cid, cpos, clen, mask = (
        ct.cid[idx],
        ct.cpos[idx],
        ct.clen[idx],
        ct.mask[idx],
    )  # (B, M, n)
    M = cid.shape[1]
    home = states.long()[:, None, :].expand(B, M, n)
    hid, hpos = cid.gather(2, home), cpos.gather(2, home)
    L = clen
    reach = hid == cid
    t = torch.where(
        reach, (cpos - hpos) % L, torch.zeros_like(L)
    )  # m^t brings the piece at j home
    d = torch.minimum(t, L - t) * reach
    lo = torch.log(ct.order[idx].float())[:, :, None].expand(B, M, n)
    per = torch.stack(
        [
            (L > 1).to(dt),
            reach.to(dt),
            torch.log1p(d.to(dt)),
            (2 * d / L).to(dt),
            torch.log(L.to(dt)),
            torch.log(clen.gather(2, home).to(dt)),
            lo,
        ],
        -1,
    )  # (B, M, n, 7)
    dbest = (
        torch.where(reach, d.to(dt), torch.full_like(d, big, dtype=dt))
        .masked_fill(~mask[:, :, None], big)
        .amin(1)
    )
    anyr = dbest < big
    piece = torch.cat(
        _agg(per, mask)
        + [
            torch.where(anyr, torch.log1p(dbest), torch.zeros_like(dbest))[..., None],
            anyr.to(dt)[..., None],
        ],
        -1,
    )

    # pairs (j, j')
    ci, cj = cid[:, :, :, None], cid[:, :, None, :]
    hi, hj = hid[:, :, :, None], hid[:, :, None, :]
    ri, rj = reach[:, :, :, None], reach[:, :, None, :]
    both = ri & rj
    N1 = n + 1
    flat = (
        (L[:, :, :, None] * N1 + L[:, :, None, :]) * N1 + t[:, :, :, None]
    ) * N1 + t[:, :, None, :]
    jt = ct.crt.view(-1)[flat.clamp(min=0)]  # (B, M, n, n)
    fix = both & (jt >= 0)
    jd = torch.where(fix, jt, torch.zeros_like(jt)).to(dt)
    extra = (jd - torch.maximum(d[:, :, :, None], d[:, :, None, :]).to(dt)).clamp(
        min=0
    ) * fix
    per2 = torch.stack(
        [
            (ci == cj).to(dt),
            (hi == hj).to(dt),
            both.to(dt),
            fix.to(dt),
            torch.log1p(jd),
            torch.log1p(extra),
        ],
        -1,
    )
    jbest = (
        torch.where(fix, jd, torch.full_like(jd, big))
        .masked_fill(~mask[:, :, None, None], big)
        .amin(1)
    )
    anyf = jbest < big
    pair = torch.cat(
        _agg(per2, mask)
        + [
            torch.where(anyf, torch.log1p(jbest), torch.zeros_like(jbest))[..., None],
            anyf.to(dt)[..., None],
        ],
        -1,
    )
    return piece, pair, ct.glob[idx].to(dt)


# ----- networks ---------------------------------------------------------------------------------


def _cyc(base):
    class CycleNet(base):
        """FourierNet (or its classifier) with cycle-structure channels appended to the piece, pair and
        glob features (see cycle_features). Needs pool.cycle (set by the wrapped attach_pool)."""

        def _setup(self, *a, **kw):
            super()._setup(*a, **kw)
            self.spec.piece += PIECE_EXTRA
            self.spec.pair += PAIR_EXTRA
            self.spec.glob += GLOB_EXTRA

        def features(self, states, tables, idx):
            piece, pair, glob = super().features(states, tables, idx)
            with torch.autocast(device_type=states.device.type, enabled=False):
                p2, q2, g2 = cycle_features(states, self.pool.cycle, idx)
            return (
                torch.cat([piece, p2], -1),
                torch.cat([pair, q2], -1),
                torch.cat([glob, g2], -1),
            )

    CycleNet.__name__ = "Cycle" + base.__name__
    return CycleNet


CYC_ARMS = {
    "fourier_exact_cyc": ("fourier_cyc", "exact"),
    "fourier_exact_ce_cyc": ("fourier_ce_cyc", "exact"),
}


def register():
    """Add the cycle arms to permutation_puzzles.exact_experiments (idempotent). exact_experiments.run_arm looks up ARMS, ARM_LOSS,
    make_net and attach_pool as module globals at call time."""
    from permutation_puzzles import exact_experiments as fd

    if getattr(fd, "_cycle_registered", False):
        return
    fd.ARMS.update(CYC_ARMS)
    fd.ARM_LOSS["fourier_exact_ce_cyc"] = "ce"
    make_net0, attach0 = fd.make_net, fd.attach_pool

    def make_net(kind, adv_hidden=128, n=9, num_classes=None, decode="mean"):
        if kind == "fourier_cyc":
            return _cyc(fd._pool_fourier_class())(ks=fd.FOURIER_KS, **fd.FOURIER_SPEC)
        if kind == "fourier_ce_cyc":
            if num_classes is None:
                raise ValueError("fourier_ce_cyc needs num_classes")
            return _cyc(fd._pool_fourier_ce_class())(
                ks=fd.FOURIER_KS,
                num_classes=num_classes,
                decode=decode,
                **fd.FOURIER_SPEC,
            )
        return make_net0(kind, adv_hidden, n, num_classes, decode)

    def attach_pool(net, perms, mask):
        pool = attach0(net, perms, mask)
        if net.__class__.__name__.startswith("Cycle"):
            pool.cycle = CycleTables(perms, mask)
        return pool

    fd.make_net, fd.attach_pool, fd._cycle_registered = make_net, attach_pool, True
