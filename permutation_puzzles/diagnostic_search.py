"""Beam search used by the exact-distance diagnostics."""

import torch
from .value_iteration import value_of
from .search import state_hash


@torch.no_grad()
def beam(net, start, perms, mask, width, max_depth, mode, chunk=8192):
    """Beam search with scoring mode "value" (V(s o g)), "policy" (cumulative log pi), "both"
    (V(s o g) - log pi(g | s)), or "q" (net.q_values(s)[g] = V(s) + A(s, g)). Returns (solution length or -1, nodes generated)."""
    P, M, n = perms.shape
    dev = start.device
    ident = torch.arange(n, device=dev)
    bm = start.unsqueeze(1)
    cum = torch.zeros(P, 1, device=dev)
    alive = torch.ones((P, 1), dtype=torch.bool, device=dev)
    length = torch.where((start == ident).all(1), 0, -1).long()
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
        solved = ((succ == ident).all(-1) & valid).flatten(1).any(1)
        length = torch.where(solved & (length < 0), depth, length)
        todo = length < 0
        valid = valid & todo[:, None, None]
        if not valid.any():
            break
        logp = torch.zeros(P, W, M, device=dev)
        if (
            mode == "q"
        ):  # net.q_values(parents) -> (b, M) scores Q(s, g), lower is better
            pw, ww = (alive & todo[:, None]).nonzero(as_tuple=True)
            score = torch.full((P, W, M), float("inf"), device=dev)
            if len(pw):
                score[pw, ww] = torch.cat(
                    [
                        net.q_values(
                            bm[pw[i : i + chunk], ww[i : i + chunk]],
                            perms[pw[i : i + chunk]],
                            mask[pw[i : i + chunk]],
                        ).float()
                        for i in range(0, len(pw), chunk)
                    ]
                )
        elif mode in ("policy", "both"):
            pw, ww = (alive & todo[:, None]).nonzero(as_tuple=True)
            lp = (
                torch.cat(
                    [
                        net.log_policy(
                            bm[pw[i : i + chunk], ww[i : i + chunk]],
                            perms[pw[i : i + chunk]],
                            mask[pw[i : i + chunk]],
                        )
                        for i in range(0, len(pw), chunk)
                    ]
                )
                if len(pw)
                else torch.zeros(0, M, device=dev)
            )
            logp[pw, ww] = lp.clamp(min=-1e4)
        if mode == "q":
            pass
        elif mode == "policy":
            score = -(cum.unsqueeze(2) + logp)
        else:
            vv = torch.full((P, W, M), float("inf"), device=dev)
            p, w, j = valid.nonzero(as_tuple=True)
            vv[p, w, j] = torch.cat(
                [
                    value_of(
                        net,
                        succ[p[i : i + chunk], w[i : i + chunk], j[i : i + chunk]],
                        perms[p[i : i + chunk]],
                        mask[p[i : i + chunk]],
                    ).float()
                    for i in range(0, len(p), chunk)
                ]
            )
            score = vv if mode == "value" else vv - logp
        score = score.masked_fill(~valid, float("inf")).reshape(P, W * M)
        newcum = (cum.unsqueeze(2) + logp).reshape(P, W * M)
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
        cum = newcum.gather(1, idx)
        alive = torch.isfinite(best)
    return length, nodes
