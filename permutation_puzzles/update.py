"""Bellman, histogram and edge-Lipschitz updates used in the paper."""

import math
import torch
import torch.nn.functional as F
from permutation_puzzles.settings import SETTINGS
from permutation_puzzles.objectives import hl_targets, regression_loss
from permutation_puzzles.sampling import sample, pair_bound, bound_from_tables
from permutation_puzzles.exact_distances import rank_t
from permutation_puzzles.value_iteration import successor_values, value_of

MICROBATCH = 512


def learning_rate(step, total, config):
    if not config["stable_targets"]:
        return SETTINGS["lr"]
    if step < SETTINGS["warmup"]:
        return SETTINGS["lr"] * (step + 1) / SETTINGS["warmup"]
    progress = (step - SETTINGS["warmup"]) / max(1, total - 1 - SETTINGS["warmup"])
    return SETTINGS["min_lr"] + (SETTINGS["lr"] - SETTINGS["min_lr"]) * 0.5 * (
        1 + math.cos(math.pi * progress)
    )


def compute_update(
    net,
    target,
    optimizer,
    p,
    m,
    diam,
    labels,
    config,
    step,
    total,
    seed,
    batch=4096,
    replay=None,
    sampler=None,
):
    n = p.shape[-1]
    s, ids, lengths, is_uniform, alpha, gen = (sample if sampler is None else sampler)(
        p, m, diam, config, step, total, seed, batch
    )
    upper = torch.full((batch,), torch.inf, device=p.device)
    if replay is not None and len(replay):
        # Sampling base 80% at static 50/50 gives exactly 40/40 after replacement.
        nr = round(batch * 0.2)
        ui = is_uniform.nonzero().flatten()
        si = (~is_uniform).nonzero().flatten()
        # Nearest integer 20/40/40 split, with selection uniform within each source.
        a = ui[torch.randperm(len(ui), device=p.device, generator=gen)[: nr // 2]]
        b = si[torch.randperm(len(si), device=p.device, generator=gen)[: nr - nr // 2]]
        rows = torch.cat([a, b])
        rs, ri, ru = replay.draw(nr, gen)
        s[rows] = rs
        ids[rows] = ri
        upper[rows] = ru
        is_uniform[rows] = True  # Replay always gets Bellman, never diffusion length.
    pp, mm = p[ids], m[ids]
    solved = (s == torch.arange(n, device=s.device)).all(1)
    with torch.no_grad():
        torch.backends.cuda.matmul.allow_tf32 = not config["stable_targets"]
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=not config["stable_targets"]
        ):
            succ, tv = successor_values(
                target, s, pp, mm, value_chunk=SETTINGS["value_chunk"]
            )
        torch.backends.cuda.matmul.allow_tf32 = True
        bellman = 1 + tv.clamp(min=0).amin(1)
        y = bellman
        if config["loss"] == "exact":
            assert labels is not None
            y = labels[ids, rank_t(s)].float()
        if config["curriculum"] == "diffusion":
            y = torch.where(is_uniform, y, (1 - alpha) * lengths + alpha * y)
        if config["floor"]:
            lower = (
                bound_from_tables(s, net.bound_tables, ids)
                if net.bound_tables is not None
                else pair_bound(s, pp, mm)
            )
            y = torch.maximum(y, lower)
        y = torch.minimum(y, upper)
        y = torch.where(solved, 0.0, y)
        rank_good = rank_bad = rank_rows = None
        if config["rank"] == "oracle" or (
            config["rank"] == "bootstrap" and step >= SETTINGS["rank_start"]
        ):
            metric = (
                labels[ids[:, None], rank_t(succ)].float()
                if config["rank"] == "oracle"
                else tv
            )
            metric = metric.masked_fill(~mm, torch.inf)
            best = metric.amin(1)
            good = mm & (metric == best[:, None])
            bad = mm & (metric >= best[:, None] + SETTINGS["rank_margin"])
            rank_rows = bad.any(1) & ~solved
            # Every row has a real positive; give empty negative rows a dummy that will be masked.
            rank_good = torch.multinomial(good.float(), 1, generator=gen).squeeze(1)
            rank_bad = torch.multinomial(
                torch.where(rank_rows[:, None], bad, mm).float(), 1, generator=gen
            ).squeeze(1)
        neighbor = torch.multinomial(mm.float(), 1, generator=gen).squeeze(1)
    optimizer.zero_grad(set_to_none=True)
    sums = dict(loss=0.0, primary=0.0, lipschitz=0.0, ranking=0.0, pred_mean=0.0)
    for first in range(0, batch, MICROBATCH):
        last = min(first + MICROBATCH, batch)
        sl = slice(first, last)
        weight = (last - first) / batch
        ss, ps, ms = s[sl], pp[sl], mm[sl]
        raw = net.raw(ss, ps, ms)
        if net.histogram:
            pred = (raw.float().softmax(-1) * net.centers).sum(-1)
            primary = (
                -(hl_targets(y[sl], net.edges) * raw.float().log_softmax(-1))
                .sum(-1)
                .mean()
            )
        else:
            pred = raw
            primary = regression_loss(pred, y[sl], config["loss"], config["tau"])
        anchored = torch.where(solved[sl], 0.0, pred)
        lip = pred.new_zeros(())
        ranking = pred.new_zeros(())
        if config["lipschitz"]:
            ns = succ[torch.arange(first, last, device=p.device), neighbor[sl]]
            nv = value_of(net, ns, ps, ms)
            lip = (anchored - nv).abs().sub(1).relu().square().mean()
        if rank_rows is not None and rank_rows[sl].any():
            rows = torch.arange(first, last, device=p.device)[rank_rows[sl]]
            positive = succ[rows, rank_good[rows]]
            negative = succ[rows, rank_bad[rows]]
            vp = value_of(net, positive, pp[rows], mm[rows])
            vn = value_of(net, negative, pp[rows], mm[rows])
            # Normalize by the full batch, making missing valid pairs contribute zero.
            ranking = F.softplus(
                SETTINGS["rank_beta"] * (vp - vn + SETTINGS["rank_margin"])
            ).sum() / (last - first)
        loss = primary + config["lipschitz"] * lip + config["rank_weight"] * ranking
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at {step}: {float(loss)}")
        (loss * weight).backward()
        for key, value in [
            ("loss", loss),
            ("primary", primary),
            ("lipschitz", lip),
            ("ranking", ranking),
            ("pred_mean", pred.mean()),
        ]:
            sums[key] += float(value.detach()) * weight
    norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(),
        SETTINGS["grad_clip"] if config["stable_targets"] else torch.inf,
        error_if_nonfinite=True,
    )
    lr = learning_rate(step, total, config)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.step()
    with torch.no_grad():
        if config["stable_targets"]:
            torch._foreach_lerp_(
                list(target.parameters()), list(net.parameters()), SETTINGS["ema"]
            )
        elif (step + 1) % SETTINGS["target_every"] == 0:
            target.load_state_dict(net.state_dict())
    sums.update(
        target_mean=float(y.mean()),
        target_max=float(y.max()),
        grad_norm=float(norm),
        lr=lr,
        histogram_clipped=float(
            ((y < 0) | (y > SETTINGS[f"n{n}_support"])).float().mean()
        ),
        uniform_fraction=float(is_uniform.float().mean()),
    )
    return sums
