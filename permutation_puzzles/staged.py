"""Staged solving with exact projected distances and piece-group flags."""

from __future__ import annotations

import io
import itertools
import time
from math import factorial

import numpy as np
import torch
import torch.nn.functional as F

from permutation_puzzles.exact_experiments import (
    _widen,
    attach_pool,
    build_tables,
    make_net,
    pad,
)
from permutation_puzzles.diagnostic_search import beam
from permutation_puzzles.move_sets import est_diameter
from permutation_puzzles.search import state_hash
from permutation_puzzles.exact_distances import rank_t

SETTINGS = {
    "batch": 4096,
    "lr": 5e-4,
    "scramble_cap": 50,
    "seed": 0,
    "log_every": 500,
    "table_chunk": 16,
    "proj_chunk": 64,
    "diag_per_set": 400,
    "diag_walk": 30,
}


def groups_for(n: int, k: int = 3) -> list[list[int]]:
    """Contiguous groups of pieces, e.g. n = 9 -> [[0, 1, 2], [3, 4, 5], [6, 7, 8]]."""
    return [a.tolist() for a in np.array_split(np.arange(n), k)]


def cumulative(groups):
    out, acc = [], []
    for g in groups:
        acc = acc + list(g)
        out.append(sorted(acc))
    return out


def make_stage_net(K: int, n: int, cur, prev):
    """fourier_ce net plus a learned per-token stage-membership embedding. FourierNet pools its
    position tokens symmetrically and has no piece identity, so on its own it cannot tell which
    pieces a stage must bring home. Token j (position j, holding piece s[j]) gets emb[label[s[j]]],
    label = 2 for pieces of earlier stages, 1 for this stage's new pieces, 0 otherwise."""
    from permutation_puzzles.exact_experiments import (
        FOURIER_KS,
        FOURIER_SPEC,
        _pool_fourier_ce_class,
    )

    base = _pool_fourier_ce_class()

    class StageNet(base):
        def __init__(self):
            super().__init__(ks=FOURIER_KS, num_classes=K, **FOURIER_SPEC)
            d = self.ln.normalized_shape[0]
            lab = torch.zeros(n, dtype=torch.long)
            lab[list(cur)] = 1
            if prev:
                lab[list(prev)] = 2
            self.register_buffer("piece_label", lab)
            self.flag = torch.nn.Embedding(3, d)

        def embed(self, states, perms, mask):
            piece, pair, glob = self.features(
                states, self.pool.tables, self.pool.index(perms)
            )
            off = ~torch.eye(n, dtype=torch.bool, device=states.device)
            t = self.phi1(piece) + self.flag(self.piece_label[states])
            p = self.phi2(pair)
            p_mean = (p * off[None, :, :, None]).sum(2) / (n - 1)
            p_max = p.masked_fill(~off[None, :, :, None], float("-inf")).amax(2)
            t = self.ln(self.tok(torch.cat([t, p_mean, p_max], dim=-1)))
            return torch.cat([t.mean(1), t.amax(1), glob], dim=-1)

    return StageNet()


# ----- exact stage distances ----------------------------------------------------------------------


class StageTable:
    """Exact distance to 'every piece in `pieces` home' for each move set of (perms, mask).
    If len(pieces) >= n - 1 the goal is the identity and the full n! table is used."""

    def __init__(self, perms, mask, pieces, table_chunk=16, proj_chunk=64):
        P, M, n = perms.shape
        dev = perms.device
        self.n, self.pieces = n, torch.as_tensor(sorted(pieces), device=dev)
        self.full = len(pieces) >= n - 1
        if self.full:
            self.tab = build_tables(perms, mask, table_chunk)
            return
        k = len(pieces)
        arr = torch.as_tensor(
            list(itertools.permutations(range(n), k)), device=dev
        )  # (S, k) positions
        self.powers = n ** torch.arange(k, device=dev)
        self.lut = torch.full((n**k,), -1, dtype=torch.long, device=dev)
        self.lut[(arr * self.powers).sum(1)] = torch.arange(len(arr), device=dev)
        S = len(arr)
        goal = int(self.lut[(self.pieces * self.powers).sum()])
        inv = torch.argsort(perms, 2)  # piece at position q moves to inv[q]
        self.tab = torch.empty((P, S), dtype=torch.int8, device=dev)
        for i in range(0, P, proj_chunk):
            iv, mk = inv[i : i + proj_chunk], mask[i : i + proj_chunk]
            c = len(iv)
            newpos = (
                iv[:, :, None, :]
                .expand(c, M, S, n)
                .gather(3, arr[None, None].expand(c, M, S, k))
            )
            succ = self.lut[(newpos * self.powers).sum(-1)].view(c, M * S)
            d = torch.full((c, S), 127, dtype=torch.int16, device=dev)
            d[:, goal] = 0
            while True:
                nb = d.gather(1, succ).view(c, M, S).masked_fill(~mk[:, :, None], 127)
                new = torch.minimum(d, (nb.min(1).values + 1).clamp(max=127))
                if torch.equal(new, d):
                    break
                d = new
            assert (d < 127).all(), "a stage goal is unreachable"
            self.tab[i : i + c] = d.to(torch.int8)

    def index(self, s):
        if self.full:
            return rank_t(s)
        pos = torch.argsort(s, -1)[..., self.pieces]
        return self.lut[(pos * self.powers).sum(-1)]

    def __call__(self, p, s):
        """p (...,) set indices, s (..., n) states -> (...,) long distances."""
        return self.tab[p, self.index(s)].long()


def is_home(s, pieces):
    pc = torch.as_tensor(pieces, device=s.device)
    return (s[..., pc] == pc).all(-1)


# ----- sampling -------------------------------------------------------------------------------


def random_home(B, n, pieces, gen, device):
    """B states with every piece in `pieces` home and the others placed uniformly at random."""
    s = torch.arange(n, device=device).repeat(B, 1)
    rest = torch.as_tensor([i for i in range(n) if i not in set(pieces)], device=device)
    if len(rest):
        s[:, rest] = rest[
            torch.argsort(torch.rand(B, len(rest), device=device, generator=gen), 1)
        ]
    return s


def walk(s, perms, mask, lengths, gen):
    """Random walks: sample b takes lengths[b] random real moves from s[b]."""
    B = len(s)
    ar = torch.arange(B, device=s.device)
    for t in range(int(lengths.max()) if len(lengths) else 0):
        j = torch.multinomial(mask.float(), 1, generator=gen).squeeze(1)
        s = torch.where((lengths > t).unsqueeze(1), torch.gather(s, 1, perms[ar, j]), s)
    return s


def stage_batch(B, prev, cur, perms, mask, scr_max, gen):
    """Thirds: walks from C_k-home states, walks from C_{k-1}-home states (uniform if k = 1), uniform."""
    n = perms.shape[2]
    dev = perms.device
    a, b = B // 3, B // 3
    c = B - a - b
    L = lambda m, off: (
        torch.rand(m, device=dev, generator=gen) * (scr_max[off : off + m] + 1)
    ).long()
    s1 = walk(random_home(a, n, cur, gen, dev), perms[:a], mask[:a], L(a, 0), gen)
    s2 = walk(
        random_home(b, n, prev, gen, dev),
        perms[a : a + b],
        mask[a : a + b],
        L(b, a),
        gen,
    )
    s3 = torch.argsort(torch.rand(c, n, device=dev, generator=gen), 1)
    return torch.cat([s1, s2, s3])


# ----- evaluation helpers ---------------------------------------------------------------------


@torch.no_grad()
def net_values(net, s, perms, mask, goal_pieces=None, chunk=32768):
    v = (
        torch.cat(
            [
                net(s[i : i + chunk], perms[i : i + chunk], mask[i : i + chunk]).float()
                for i in range(0, len(s), chunk)
            ]
        )
        if len(s)
        else torch.zeros(0, device=s.device)
    )
    if goal_pieces is not None:
        v = torch.where(is_home(s, goal_pieces), torch.zeros_like(v), v)
    return v


@torch.no_grad()
def stage_diagnostics(
    net, prev, cur, perms, mask, table, per_set, walk_len, gen
) -> dict:
    """Greedy step accuracy and value error by exact stage distance, on states like the ones the
    stage search sees: walks of 0..walk_len moves from random C_{k-1}-home states."""
    P, M, n = perms.shape
    dev = perms.device
    p = torch.arange(P, device=dev).repeat_interleave(per_set)
    s = walk(
        random_home(len(p), n, prev, gen, dev),
        perms[p],
        mask[p],
        torch.randint(0, walk_len + 1, (len(p),), device=dev, generator=gen),
        gen,
    )
    d = table(p, s)
    keep = d > 0
    s, p, d = s[keep], p[keep], d[keep]
    v = net_values(net, s, perms[p], mask[p], cur)
    succ = torch.gather(s.unsqueeze(1).expand(len(s), M, n), 2, perms[p])
    flat = succ.reshape(-1, n)
    pf = p.repeat_interleave(M)
    vs = (
        net_values(net, flat, perms[pf], mask[pf], cur)
        .view(len(s), M)
        .masked_fill(~mask[p], float("inf"))
    )
    ds = table(pf, flat).view(len(s), M)
    good = ds.gather(1, vs.argmin(1, keepdim=True)).squeeze(1) == d - 1
    out = {}
    for k in range(1, int(d.max()) + 1):
        sel = d == k
        if sel.sum() >= 20:
            out[k] = {
                "count": int(sel.sum()),
                "step_acc": float(good[sel].float().mean()),
                "V_mean": float(v[sel].mean()),
                "mae": float((v[sel] - k).abs().mean()),
            }
    return out


@torch.no_grad()
def stage_beam(
    net,
    start,
    perms,
    mask,
    width,
    max_depth,
    goal,
    next_net=None,
    next_goal=None,
    chunk=8192,
):
    """Value-scored beam toward 'every piece in `goal` home'. Returns (length or -1, nodes, end state).
    Among goal states reached at the first successful depth, the one with the lowest next_net value
    (pinned to 0 if it is already a next-stage goal) is handed on."""
    P, M, n = perms.shape
    dev = start.device
    bm = start.unsqueeze(1)
    alive = torch.ones((P, 1), dtype=torch.bool, device=dev)
    length = torch.where(is_home(start, goal), 0, -1).long()
    end = start.clone()
    nodes = torch.zeros(P, dtype=torch.long, device=dev)
    for depth in range(1, max_depth + 1):
        todo = length < 0
        if not todo.any():
            break
        W = bm.shape[1]
        succ = torch.gather(
            bm.unsqueeze(2).expand(P, W, M, n), 3, perms.unsqueeze(1).expand(P, W, M, n)
        )
        valid = alive.unsqueeze(2) & mask.unsqueeze(1) & todo[:, None, None]
        nodes += valid.flatten(1).sum(1)
        hitm = (is_home(succ, goal) & valid).reshape(P, W * M)
        hit = hitm.any(1)
        if hit.any():
            sf = succ.reshape(P, W * M, n)
            sc = torch.zeros((P, W * M), device=dev)
            if next_net is not None:
                pp, jj = hitm.nonzero(as_tuple=True)
                sc[pp, jj] = torch.cat(
                    [
                        net_values(
                            next_net,
                            sf[pp[i : i + chunk], jj[i : i + chunk]],
                            perms[pp[i : i + chunk]],
                            mask[pp[i : i + chunk]],
                            next_goal,
                        )
                        for i in range(0, len(pp), chunk)
                    ]
                )
            pick = sc.masked_fill(~hitm, float("inf")).argmin(1)
            hp = hit.nonzero(as_tuple=True)[0]
            end[hp] = sf[hp, pick[hp]]
            length[hp] = depth
        todo = length < 0
        valid = valid & todo[:, None, None]
        if not valid.any():
            break
        vv = torch.full((P, W, M), float("inf"), device=dev)
        p, w, j = valid.nonzero(as_tuple=True)
        vv[p, w, j] = torch.cat(
            [
                net_values(
                    net,
                    succ[p[i : i + chunk], w[i : i + chunk], j[i : i + chunk]],
                    perms[p[i : i + chunk]],
                    mask[p[i : i + chunk]],
                )
                for i in range(0, len(p), chunk)
            ]
        )
        score = vv.masked_fill(~valid, float("inf")).reshape(P, W * M)
        succ, valid = succ.reshape(P, W * M, n), valid.reshape(P, W * M)
        h = torch.where(
            valid,
            state_hash(succ),
            torch.full((P, W * M), torch.iinfo(torch.int64).min, device=dev),
        )
        hs, order = h.sort(1)
        dup = torch.zeros_like(valid)
        dup.scatter_(
            1, order[:, 1:], (hs[:, 1:] == hs[:, :-1]) & valid.gather(1, order[:, 1:])
        )
        score = score.masked_fill(dup, float("inf"))
        k = min(width, W * M)
        best, idx = score.topk(k, dim=1, largest=False)
        bm = succ.gather(1, idx.unsqueeze(-1).expand(P, k, n))
        alive = torch.isfinite(best)
    return length, nodes, end


@torch.no_grad()
def staged_solve(nets, starts, perms, mask, width, max_depths, cum):
    """Run the stages in order. Returns total length (-1 if any stage failed), (K, P) stage lengths
    (-1 failed / not reached), total nodes."""
    P, K = len(starts), len(nets)
    dev = starts.device
    s = starts.clone()
    ok = torch.ones(P, dtype=torch.bool, device=dev)
    stage_len = torch.full((K, P), -1, dtype=torch.long, device=dev)
    nodes = torch.zeros(P, dtype=torch.long, device=dev)
    for k in range(K):
        r = ok.nonzero(as_tuple=True)[0]
        if not len(r):
            break
        nxt = nets[k + 1] if k + 1 < K else None
        L, N, e = stage_beam(
            nets[k],
            s[r],
            perms[r],
            mask[r],
            width,
            max_depths[k],
            cum[k],
            nxt,
            cum[k + 1] if nxt is not None else None,
        )
        stage_len[k, r] = L
        nodes[r] += N
        s[r] = e
        ok[r] = L >= 0
    total = torch.where(ok, stage_len.clamp(min=0).sum(0), torch.full_like(nodes, -1))
    return total, stage_len, nodes


# ----- training -------------------------------------------------------------------------------


def setup(pool, n_test, device):
    n = len(pool[0][0])
    test_sets, train_sets = pool[:n_test], pool[n_test:]
    perms_tr, mask_tr = pad(train_sets, n, device)
    perms_te, mask_te = pad(test_sets, n, device)
    M = max(perms_tr.shape[1], perms_te.shape[1])
    perms_tr, mask_tr = _widen(perms_tr, mask_tr, M, n)
    perms_te, mask_te = _widen(perms_te, mask_te, M, n)
    return n, train_sets, test_sets, perms_tr, mask_tr, perms_te, mask_te


def train_stage(
    stage: int,
    pool: list,
    n_test: int,
    steps: int,
    settings: dict | None = None,
    device=None,
    groups=None,
    log=print,
    progress=None,
) -> dict:
    """Train the stage-`stage` (0-based) classifier on pool[n_test:]; diagnostics on pool[:n_test]."""
    cfg = {**SETTINGS, **(settings or {})}
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    t_all = time.time()
    n, train_sets, test_sets, perms_tr, mask_tr, perms_te, mask_te = setup(
        pool, n_test, device
    )
    groups = groups or groups_for(n)
    cum = cumulative(groups)
    cur, prev = cum[stage], (cum[stage - 1] if stage > 0 else [])
    scr_max = torch.as_tensor(
        [min(cfg["scramble_cap"], 2 * est_diameter(n, len(s))) for s in train_sets],
        device=device,
    )

    t = time.time()
    tab_tr = StageTable(perms_tr, mask_tr, cur, cfg["table_chunk"], cfg["proj_chunk"])
    tab_te = StageTable(perms_te, mask_te, cur, cfg["table_chunk"], cfg["proj_chunk"])
    table_seconds = time.time() - t
    K = int(tab_tr.tab.max()) + 1
    log(
        f"[stage {stage + 1}] pieces {cur}: tables in {table_seconds:.0f}s, {K} classes (test max {int(tab_te.tab.max())})"
    )

    torch.manual_seed(cfg["seed"] + stage)
    gen = torch.Generator(device=device).manual_seed(cfg["seed"] + 1 + stage)
    net = (
        make_stage_net(K, n, cur, prev).to(device)
        if cfg.get("stage_flags", True)
        else make_net("fourier_ce", n=n, num_classes=K).to(device)
    )
    attach_pool(net, torch.cat([perms_tr, perms_te]), torch.cat([mask_tr, mask_te]))
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    B = cfg["batch"]
    history, losses, accs, t0 = [], [], [], time.time()
    start = (
        progress.restore(net, None, opt, gen, history) if progress is not None else 0
    )
    for step in range(start, steps):
        if progress is not None:
            progress.boundary(step)
        p = torch.randint(len(train_sets), (B,), device=device, generator=gen)
        perms, mask = perms_tr[p], mask_tr[p]
        s = stage_batch(B, prev, cur, perms, mask, scr_max[p], gen)
        y = tab_tr(p, s).clamp(0, K - 1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = net.logits(s, perms, mask)
        logits = logits.float()
        loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        accs.append((logits.argmax(-1) == y).float().mean().item())
        if (step + 1) % cfg["log_every"] == 0 or step + 1 == steps:
            row = {
                "step": step + 1,
                "loss": float(np.mean(losses)),
                "class_acc": float(np.mean(accs)),
                "minutes": (time.time() - t0) / 60,
            }
            history.append(row)
            losses, accs = [], []
            log(
                f"[stage {stage + 1}] step {row['step']:6d} loss {row['loss']:.4f} acc {row['class_acc']:.3f} {row['minutes']:.1f} min"
            )
    if progress is not None:
        progress.boundary(steps, final=True)
    train_seconds = time.time() - t0
    net.eval()
    g = torch.Generator(device=device).manual_seed(4321)
    diag = stage_diagnostics(
        net,
        prev,
        cur,
        perms_te,
        mask_te,
        tab_te,
        cfg["diag_per_set"],
        cfg["diag_walk"],
        g,
    )
    log(
        f"[stage {stage + 1}] step acc by stage distance: "
        + " ".join(f"{k}:{v['step_acc']:.2f}" for k, v in diag.items())
    )
    buf = io.BytesIO()
    torch.save(net.state_dict(), buf)
    return {
        "stage": stage + 1,
        "pieces": cur,
        "prev": prev,
        "num_classes": K,
        "steps": steps,
        "settings": cfg,
        "train_max_distance": K - 1,
        "test_max_distance": int(tab_te.tab.max()),
        "table_seconds": table_seconds,
        "train_seconds": train_seconds,
        "total_seconds": time.time() - t_all,
        "history": history,
        "unseen_states": diag,
        "weights": buf.getvalue(),
    }


# ----- evaluation -----------------------------------------------------------------------------


def uniform_starts(n_sets: int, per_set: int, n: int, seed: int = 703) -> np.ndarray:
    """The same starts as permutation_puzzles.staged_check_n9: default_rng(seed + set).permutation(n)."""
    out = []
    for i in range(n_sets):
        rng = np.random.default_rng(seed + i)
        out.append(np.stack([rng.permutation(n) for _ in range(per_set)]))
    return np.concatenate(out)


def _load(state, K, n, perms, mask, device, cur=None, prev=None):
    sd = torch.load(io.BytesIO(state), map_location=device, weights_only=True)
    net = (
        make_stage_net(K, n, cur, prev)
        if "flag.weight" in sd
        else make_net("fourier_ce", n=n, num_classes=K)
    ).to(device)
    net.load_state_dict(sd)
    net.eval()
    attach_pool(net, perms, mask)
    return net


def _ratio_stats(L, opt):
    ok = L >= 0
    r = (L[ok].float() / opt[ok].float().clamp(min=1)).cpu().numpy()
    if not len(r):
        return {}
    return {
        "ratio_mean": float(r.mean()),
        "ratio_p90": float(np.percentile(r, 90)),
        "ratio_max": float(r.max()),
        "within_2x": float((r <= 2).mean()),
        "within_3x": float((r <= 3).mean()),
        "len_mean": float(L[ok].float().mean()),
        "excess_mean": float((L[ok] - opt[ok]).float().mean()),
    }


@torch.no_grad()
def evaluate(
    stage_states: list[bytes],
    stage_K: list[int],
    baseline_state: bytes | None,
    baseline_K: int | None,
    pool: list,
    n_test: int,
    per_set: int,
    widths,
    device=None,
    groups=None,
    log=print,
    stage_flags=True,
) -> dict:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all = time.time()
    n, _, _, _, _, perms_te, mask_te = setup(pool, n_test, device)
    groups = groups or groups_for(n)
    cum = cumulative(groups)
    nets = [
        _load(
            st,
            K,
            n,
            perms_te,
            mask_te,
            device,
            cum[k] if stage_flags else None,
            (cum[k - 1] if k else []) if stage_flags else None,
        )
        for k, (st, K) in enumerate(zip(stage_states, stage_K))
    ]
    full = build_tables(perms_te, mask_te, 16)
    stage_tabs = [StageTable(perms_te, mask_te, c) for c in cum]
    max_depths = [2 * int(t.tab.max()) for t in stage_tabs]
    starts = torch.as_tensor(uniform_starts(n_test, per_set, n), device=device)
    idx = torch.arange(n_test, device=device).repeat_interleave(per_set)
    P_, M_ = perms_te[idx], mask_te[idx]
    opt = full[idx, rank_t(starts)].long()
    out = {
        "n_starts": len(starts),
        "opt_mean": float(opt.float().mean()),
        "max_depths": max_depths,
        "widths": {},
    }
    base = (
        _load(baseline_state, baseline_K, n, perms_te, mask_te, device)
        if baseline_state is not None
        else None
    )
    for W in widths:
        t = time.time()
        L, SL, N = staged_solve(nets, starts, P_, M_, W, max_depths, cum)
        row = {
            "staged": {
                "solved": float((L >= 0).float().mean()),
                "nodes_mean": float(N.float().mean()),
                **_ratio_stats(L, opt),
                # share of starts that reach stage k and then solve it, / that reach it
                "stage_solved_given_reached": [
                    float(
                        (SL[k] >= 0).sum()
                        / max(1, int((SL[k - 1] >= 0).sum()) if k else len(L))
                    )
                    for k in range(len(nets))
                ],
                "stage_len_mean": [
                    float(SL[k][SL[k] >= 0].float().mean())
                    if (SL[k] >= 0).any()
                    else None
                    for k in range(len(nets))
                ],
                "seconds": time.time() - t,
            },
            "lengths_staged": L.tolist(),
            "stage_lengths": SL.tolist(),
        }
        if base is not None:
            t = time.time()
            BL, BN = beam(base, starts, P_, M_, W, 2 * int(full.max()), "value")
            row["baseline"] = {
                "solved": float((BL >= 0).float().mean()),
                "nodes_mean": float(BN.float().mean()),
                **_ratio_stats(BL, opt),
                "seconds": time.time() - t,
            }
            row["lengths_baseline"] = BL.tolist()
        out["widths"][W] = row
        b = row.get("baseline", {})
        log(
            f"W={W:4d} staged solved {row['staged']['solved']:.3f} ratio {row['staged'].get('ratio_mean')} "
            f"nodes {row['staged']['nodes_mean']:.0f} | baseline solved {b.get('solved')} ratio {b.get('ratio_mean')} nodes {b.get('nodes_mean')}"
        )
    out["opt"] = opt.tolist()
    out["seconds"] = time.time() - t_all
    return out
