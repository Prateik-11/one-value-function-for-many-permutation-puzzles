"""Rank-N-Contrast and an exposure-matched classifier control."""

from __future__ import annotations

import io
import time
from math import factorial

import numpy as np
import torch
import torch.nn.functional as F

from permutation_puzzles import exact_experiments as diagnostics
from permutation_puzzles.move_sets import est_diameter
from permutation_puzzles.permutations import unrank
from permutation_puzzles.exact_distances import rank_t
from permutation_puzzles.value_iteration import scramble, successors

ARMS = {"ce_ball": 0.0, "ce_rnc": 1.0, "ce_rnc_lo": 0.25}  # arm -> rnc_weight
ARM_STEP_MULT = {}
SETTINGS = {
    **diagnostics.SETTINGS,
    "con_parents": 128,
    "con_depth": 2,
    "rnc_temp": 2.0,
    "proj_dim": 128,
    "num_classes": None,
    "ce_decode": "mean",
    "ce_extra_decodes": ("mode",),
}


# ----- network --------------------------------------------------------------------------------


def make_net(num_classes: int, proj_dim: int = 128, decode: str = "mean"):
    from permutation_puzzles.operator_features import mlp

    base = diagnostics._pool_fourier_ce_class()

    class PoolFourierCEConNet(base):
        """PoolFourierCENet plus a projection head proj(z) used only by the contrastive loss."""

        def __init__(self, *a, proj_dim: int, **kw):
            super().__init__(*a, **kw)
            z = 2 * self.ln.normalized_shape[0] + self.spec.glob
            self.proj = mlp(z, z, proj_dim)

    return PoolFourierCEConNet(
        ks=diagnostics.FOURIER_KS,
        num_classes=num_classes,
        decode=decode,
        proj_dim=proj_dim,
        **diagnostics.FOURIER_SPEC,
    )


# ----- groups: 2-move balls around parents ------------------------------------------------------


def ball(s: torch.Tensor, perms: torch.Tensor, mask: torch.Tensor, depth: int = 2):
    """Parents s (G, n) with move sets (G, M, n) -> states (G, S, n) and valid (G, S) where S = 1 + M + ... + M^depth:
    the parent, every s o g, every s o g o h, ... . Slots using padding moves and repeated states (same permutation
    earlier in the group) are invalid."""
    G, M, n = perms.shape
    levels, valids = [s[:, None]], [torch.ones(G, 1, dtype=torch.bool, device=s.device)]
    cur, cv = s[:, None], valids[0]
    for _ in range(depth):
        k = cur.shape[1]
        nxt = successors(cur.reshape(G * k, n), perms.repeat_interleave(k, 0)).view(
            G, k * M, n
        )
        cv = (cv[:, :, None] & mask[:, None, :]).reshape(G, k * M)
        levels.append(nxt)
        valids.append(cv)
        cur = nxt
    states, valid = torch.cat(levels, 1), torch.cat(valids, 1)
    r = rank_t(states.reshape(-1, n)).view(G, -1)
    S = r.shape[1]
    same = (r[:, :, None] == r[:, None, :]) & valid[:, None, :]
    earlier = torch.ones(S, S, dtype=torch.bool, device=s.device).tril(-1)
    dup = (same & earlier).any(-1)
    return states, valid & ~dup


# ----- loss -------------------------------------------------------------------------------------


def rnc_loss(
    u: torch.Tensor, y: torch.Tensor, valid: torch.Tensor, temp: float = 2.0
) -> torch.Tensor:
    """Rank-N-Contrast (Zha et al. 2023) per group. u (G, S, D) embeddings, y (G, S) integer labels, valid (G, S).
    sim(i, k) = -||u_i - u_k|| / temp;  l_ij = -sim(i,j) + logsumexp_{k != i, |y_i-y_k| >= |y_i-y_j|} sim(i,k).
    Mean over valid ordered pairs (i != j) in all groups."""
    G, S, _ = u.shape
    u = u.float()
    sim = -torch.cdist(u, u).clamp(min=0) / temp  # (G, S, S)
    diff = (y[:, :, None] - y[:, None, :]).abs().long()  # (G, S, S)
    eye = torch.eye(S, dtype=torch.bool, device=u.device)
    pair = valid[:, :, None] & valid[:, None, :] & ~eye
    if not pair.any():
        return u.sum() * 0.0
    T = int(diff[pair].max()) + 1
    # lse[g, i, t] = logsumexp over k with pair[i, k] and diff[i, k] >= t
    neg_inf = torch.finfo(sim.dtype).min
    lse = torch.stack(
        [
            sim.masked_fill(~(pair & (diff >= t)), neg_inf).logsumexp(-1)
            for t in range(T)
        ],
        -1,
    )
    denom = lse.gather(
        -1, diff.clamp(max=T - 1)
    )  # (G, S, S): denominator for each (i, j)
    return (denom - sim)[pair].mean()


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
    """Train on pool[n_test:], evaluate on pool[:n_test] (unseen) with diagnostics's diagnostics. Mirrors the
    fourier_exact_ce path of diagnostics.run_arm, plus the ball states and the RNC term."""
    cfg = {**SETTINGS, "rnc_weight": ARMS[arm], **(settings or {})}
    steps = steps * ARM_STEP_MULT.get(arm, 1)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    t_all = time.time()
    n = len(pool[0][0])
    test_sets, train_sets = pool[:n_test], pool[n_test:]
    perms_tr, mask_tr = diagnostics.pad(train_sets, n, device)
    perms_te, mask_te = diagnostics.pad(test_sets, n, device)
    M = max(perms_tr.shape[1], perms_te.shape[1])
    perms_tr, mask_tr, perms_te, mask_te = diagnostics._widen(
        perms_tr, mask_tr, M, n
    ) + diagnostics._widen(perms_te, mask_te, M, n)
    scr_max = torch.as_tensor(
        [min(cfg["scramble_cap"], 2 * est_diameter(n, len(s))) for s in train_sets],
        device=device,
    )

    t = time.time()
    tab_te = diagnostics.build_tables(perms_te, mask_te, cfg["table_chunk"])
    tab_tr = diagnostics.build_tables(perms_tr, mask_tr, cfg["table_chunk"])
    table_seconds = time.time() - t
    log(
        f"[{arm}] tables built in {table_seconds:.0f}s ({len(tab_tr)} train, {len(tab_te)} test)"
    )
    all_states = torch.as_tensor(unrank(np.arange(factorial(n)), n), device=device)
    seen = slice(0, cfg["n_seen"])

    K = int(cfg["num_classes"] or int(tab_tr.max()) + 1)
    hist = sum(
        torch.bincount(
            tab_tr[i : i + 256].flatten().long().clamp(max=K - 1), minlength=K
        )
        for i in range(0, len(tab_tr), 256)
    )
    ce_info = {
        "num_classes": K,
        "train_max_distance": int(tab_tr.max()),
        "test_max_distance": int(tab_te.max()),
        "train_class_freq": (hist.float() / hist.sum()).tolist(),
    }

    torch.manual_seed(cfg["seed"])
    gen = torch.Generator(device=device).manual_seed(cfg["seed"] + 1)
    net = make_net(K, cfg["proj_dim"], cfg["ce_decode"]).to(device)
    t = time.time()
    pool_tables = diagnostics.attach_pool(
        net, torch.cat([perms_tr, perms_te]), torch.cat([mask_tr, mask_te])
    )
    pool_info = {"seconds": time.time() - t, "bytes": pool_tables.bytes}
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    B = cfg["batch"]
    n_scr = B - int(B * cfg["uniform_frac"])
    rows = diagnostics.rank_rows(B, n_scr, cfg["con_parents"], device)
    history, acc = (
        [],
        {"loss": [], "ce": [], "rnc": [], "acc": [], "mae": [], "ball": []},
    )
    t0 = time.time()
    start = (
        progress.restore(net, None, opt, gen, history) if progress is not None else 0
    )
    for step in range(start, steps):
        if progress is not None:
            progress.boundary(step)
        p = torch.randint(
            len(train_sets), (B,), device=device, generator=gen
        )  # same draws as diagnostics.run_arm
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
        y = tab_tr[p, rank_t(s)].long()

        bs, bv = ball(
            s[rows], perms[rows], mask[rows], cfg["con_depth"]
        )  # (G, S, n), (G, S)
        G, S = bv.shape
        gi, si = bv.nonzero(as_tuple=True)
        bp = p[rows][gi]
        bx = bs[gi, si]
        by = tab_tr[bp, rank_t(bx)].long()

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            z = net.embed(
                torch.cat([s, bx]),
                torch.cat([perms, perms_tr[bp]]),
                torch.cat([mask, mask_tr[bp]]),
            )
            logits = net.out(z).float()
            yy = torch.cat([y, by]).clamp(max=K - 1)
            ce = F.cross_entropy(logits, yy)
            if cfg["rnc_weight"] > 0:
                u = torch.zeros(
                    G, S, cfg["proj_dim"], device=device, dtype=torch.float32
                )
                u = u.index_put((gi, si), net.proj(z[B:]).float())
                ylab = torch.zeros(G, S, dtype=torch.long, device=device).index_put(
                    (gi, si), by
                )
                rnc = rnc_loss(u, ylab, bv, cfg["rnc_temp"])
            else:
                rnc = None
        loss = ce + cfg["rnc_weight"] * rnc if rnc is not None else ce
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            acc["loss"].append(loss.item())
            acc["ce"].append(ce.item())
            acc["rnc"].append(rnc.item() if rnc is not None else float("nan"))
            acc["acc"].append(
                (logits[:B].argmax(-1) == y.clamp(max=K - 1)).float().mean().item()
            )
            acc["mae"].append(
                (net.decode_logits(logits[:B]) - y.float()).abs().mean().item()
            )
            acc["ball"].append(len(bx))
        if (step + 1) % cfg["log_every"] == 0 or step + 1 == steps:
            row = {
                "step": step + 1,
                "loss": float(np.mean(acc["loss"])),
                "ce": float(np.mean(acc["ce"])),
                "rnc_loss": float(np.mean(acc["rnc"])),
                "class_acc": float(np.mean(acc["acc"])),
                "value_mae": float(np.mean(acc["mae"])),
                "ball_states": float(np.mean(acc["ball"])),
                "minutes": (time.time() - t0) / 60,
            }
            history.append(row)
            acc = {k: [] for k in acc}
            log(
                f"[{arm}] step {row['step']:5d}  ce {row['ce']:.4f}  rnc {row['rnc_loss']:.4f}  acc {row['class_acc']:.3f}  "
                f"mae {row['value_mae']:.3f}  ball {row['ball_states']:.0f}  {row['minutes']:.1f} min"
            )
    if progress is not None:
        progress.boundary(steps, final=True)
    train_seconds = time.time() - t0

    net.eval()
    g = torch.Generator(device="cpu").manual_seed(
        4321
    )  # same evaluation states as diagnostics.run_arm
    log(f"[{arm}] diagnostics")
    unseen = {
        "states": diagnostics.state_diagnostics(
            net, perms_te, mask_te, tab_te, all_states, cfg["per_shell_state"], g
        ),
        "search": diagnostics.search_diagnostics(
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
        "states": diagnostics.state_diagnostics(
            net,
            perms_tr[seen],
            mask_tr[seen],
            tab_tr[seen],
            all_states,
            cfg["per_shell_state"],
            g,
        ),
        "search": diagnostics.search_diagnostics(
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
    ce_info["decode"] = cfg["ce_decode"]
    ce_info["unseen_states_by_decode"] = {}
    for dec in cfg["ce_extra_decodes"]:
        net.decode = dec
        ce_info["unseen_states_by_decode"][dec] = diagnostics.state_diagnostics(
            net,
            perms_te,
            mask_te,
            tab_te,
            all_states,
            cfg["per_shell_state"],
            torch.Generator(device="cpu").manual_seed(4321),
        )
    net.decode = cfg["ce_decode"]
    buf = io.BytesIO()
    torch.save(net.state_dict(), buf)
    return {
        "arm": arm,
        "kind": "fourier_ce_con",
        "target": "exact",
        "loss": "ce+rnc",
        "steps": steps,
        "settings": dict(cfg),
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
        "classification": ce_info,
        "fourier_pool": pool_info,
        "weights": buf.getvalue(),
    }
