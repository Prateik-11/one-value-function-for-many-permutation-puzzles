"""Per-puzzle adaptation of a pretrained value function."""

from __future__ import annotations

import copy
import io
import time

import numpy as np
import torch
import torch.nn.functional as F

from permutation_puzzles.search import beam_search
from permutation_puzzles.value_iteration import (
    Config,
    bellman_targets,
    make_net,
    pad_sets,
    scramble,
)


def evaluate_beam(net, perms_1, mask_1, starts, widths, max_depth):
    """starts (P, n) on one move set -> list of rows, one per width."""
    P = starts.shape[0]
    perms, mask = perms_1.expand(P, -1, -1), mask_1.expand(P, -1)
    rows = []
    net.eval()
    for W in widths:
        t = time.time()
        L, N = beam_search(net, starts, perms, mask, W, max_depth)
        L, N = L.cpu().numpy(), N.cpu().numpy()
        ok = L >= 0
        rows.append(
            {
                "width": W,
                "solved": float(ok.mean()),
                "nodes_mean": float(N.mean()),
                "length_mean": float(L[ok].mean()) if ok.any() else None,
                "lengths": L.tolist(),
                "seconds": time.time() - t,
            }
        )
    net.train()
    return rows


def run(
    cfg: dict,
    move_set: list,
    init_blob: bytes | None,
    *,
    steps: int = 5000,
    lr: float = 1e-4,
    batch: int = 4096,
    scramble_cap: int = 50,
    walkers: int = 65536,
    walk_init: int = 300,
    target_every: int = 100,
    eval_every: int = 1000,
    eval_states: int = 100,
    final_states: int = 200,
    eval_width: int = 128,
    final_widths=(1, 16, 128, 512),
    seed: int = 0,
    device=None,
    log=print,
    progress=None,
) -> dict:
    device = device or torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    n = len(move_set[0])
    max_depth = 6 * n
    amp = device.type == "cuda"

    net = make_net(Config(**cfg)).to(device)
    if init_blob is not None:
        net.load_state_dict(torch.load(io.BytesIO(init_blob), map_location=device))
    target = copy.deepcopy(net).eval()
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    perms_1, mask_1 = pad_sets([move_set], n, device)  # (1, M, n), (1, M)
    inv_1 = torch.argsort(
        perms_1, -1
    )  # inverse moves, for scrambling only (padding stays identity)

    def batch_sets(B):
        return perms_1.expand(B, -1, -1), mask_1.expand(B, -1), inv_1.expand(B, -1, -1)

    # walkers: long random walks, then one more move per step
    P, Mk, I = batch_sets(walkers)
    pool = scramble(I, Mk, torch.full((walkers,), walk_init, device=device), gen)

    rng = np.random.default_rng(1234)  # same test states for fine-tune and scratch
    test_all = torch.as_tensor(
        np.stack([rng.permutation(n) for _ in range(final_states)]), device=device
    )
    test_small = test_all[:eval_states]

    history = []

    def checkpoint_eval(step):
        r = evaluate_beam(net, perms_1, mask_1, test_small, [eval_width], max_depth)[0]
        history.append(
            {
                "step": step,
                "minutes": (time.time() - t0) / 60,
                "solved": r["solved"],
                "nodes_mean": r["nodes_mean"],
                "length_mean": r["length_mean"],
                "loss": float(np.mean(losses[-200:])) if losses else None,
            }
        )
        log(
            f"step {step:5d}  {history[-1]['minutes']:5.1f} min  beam{eval_width} solved {r['solved']:.2f}  "
            f"len {r['length_mean']}  loss {history[-1]['loss']}"
        )

    initial = None
    if (
        init_blob is not None
    ):  # the general network before fine-tuning, on the same final test states
        initial = evaluate_beam(
            net, perms_1, mask_1, test_all, list(final_widths), max_depth
        )
        for r in initial:
            log(
                f"before fine-tuning, beam{r['width']}: solved {r['solved']:.3f}  nodes {r['nodes_mean']:.0f}  len {r['length_mean']}"
            )
    losses, t0 = [], time.time()
    checkpoint_eval(0)
    half = batch // 2
    start = 0
    if progress is not None:
        start = progress.restore(net, target, opt, gen, history)
        if progress.restored_extra is not None:
            pool = progress.restored_extra["walker_pool"].to(device)
        progress.extra = lambda: dict(walker_pool=pool)
    for step in range(start + 1, steps + 1):
        if progress is not None:
            progress.boundary(step - 1)
        P, Mk, I = batch_sets(half)
        lengths = (
            torch.rand(half, device=device, generator=gen) * (scramble_cap + 1)
        ).long()
        s_scr = scramble(I, Mk, lengths, gen)
        j = torch.multinomial(
            mask_1.float().expand(walkers, -1), 1, generator=gen
        ).squeeze(1)
        pool = torch.gather(pool, 1, inv_1[0][j])
        idx = torch.randint(walkers, (batch - half,), device=device, generator=gen)
        s = torch.cat([s_scr, pool[idx]])
        P, Mk, _ = batch_sets(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            y = bellman_targets(target, s, P, Mk)
        loss = F.mse_loss(net(s, P, Mk), y.float())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step % target_every == 0:
            target.load_state_dict(net.state_dict())
        if step % eval_every == 0 or step == steps:
            checkpoint_eval(step)

    if progress is not None:
        progress.boundary(steps, final=True)
    train_minutes = (time.time() - t0) / 60
    final = evaluate_beam(net, perms_1, mask_1, test_all, list(final_widths), max_depth)
    for r in final:
        log(
            f"final beam{r['width']}: solved {r['solved']:.3f}  nodes {r['nodes_mean']:.0f}  len {r['length_mean']}"
        )
    buf = io.BytesIO()
    torch.save(net.state_dict(), buf)
    return {
        "history": history,
        "initial": initial,
        "final": final,
        "train_minutes": train_minutes,
        "settings": {
            "steps": steps,
            "lr": lr,
            "batch": batch,
            "scramble_cap": scramble_cap,
            "walkers": walkers,
            "walk_init": walk_init,
            "target_every": target_every,
            "pretrained": init_blob is not None,
            "seed": seed,
        },
        "weights": buf.getvalue(),
    }
