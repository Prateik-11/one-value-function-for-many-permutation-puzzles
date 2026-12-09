"""HL-Gauss/Lipschitz update and fixed-state validation curves."""

import copy
import random
import numpy as np
import torch
from permutation_puzzles.sampling import sample
from permutation_puzzles.objectives import hl_targets
from permutation_puzzles.value_iteration import successor_values, value_of
from permutation_puzzles.fourier import CACHE
from permutation_puzzles.scaling.config import RECIPE, SETTINGS as S
from permutation_puzzles.scaling.model import DepthNet


def make_models(arm, seed, pool, attach=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    net = DepthNet(arm).cuda()
    target = copy.deepcopy(net).eval().requires_grad_(False)
    memory = torch.cuda.get_device_properties(0).total_memory
    assert memory > 20 * 2**30
    CACHE.max_bytes = memory - S["gpu_reserve_gib"] * 2**30
    estimated = len(pool["p"]) * 8 * (16**2 + 16**4) * 4 * 2
    if attach and estimated + S["gpu_reserve_gib"] * 2**30 < memory:
        bank = net.attach(pool["p"], pool["m"])
        target.pool = bank
        print(f"Full analytical GPU bank: {bank.bytes / 2**30:.2f} GiB", flush=True)
    else:
        print(
            f"Bounded analytical cache: {CACHE.max_bytes / 2**30:.2f} GiB; full bank does not fit with training headroom.",
            flush=True,
        )
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=S["lr"], weight_decay=S["weight_decay"]
    )
    return net, target, optimizer


@torch.no_grad()
def targets(target, s, p, m):
    torch.backends.cuda.matmul.allow_tf32 = False
    children, values = successor_values(target, s, p, m, value_chunk=S["value_chunk"])
    torch.backends.cuda.matmul.allow_tf32 = True
    y = 1 + values.clamp(min=0).amin(1)
    solved = (s == torch.arange(16, device=s.device)).all(1)
    return children, torch.where(solved, 0.0, y), solved


def point_metrics(net, s, p, m, children, y, solved, neighbor):
    raw = net.raw(s, p, m).float()
    logp = raw.log_softmax(-1)
    q = hl_targets(y, net.edges)
    ce = -(q * logp).sum(-1)
    kl = (q * (q.clamp(min=1e-30).log() - logp)).sum(-1)
    pred = (raw.softmax(-1) * net.centers).sum(-1)
    anchored = torch.where(solved, 0.0, pred)
    ns = children[torch.arange(len(s), device=s.device), neighbor]
    nv = value_of(net, ns, p, m)
    lip = (anchored - nv).abs().sub(1).relu().square()
    return dict(
        total=ce + RECIPE["lipschitz"] * lip,
        ce=ce,
        kl=kl,
        excess=kl + RECIPE["lipschitz"] * lip,
        lipschitz=lip,
        squared_residual=(anchored - y).square(),
        prediction=anchored,
        target=y,
        clipped=(y > 50).float(),
    )


def update(net, target, optimizer, pool, step, seed, lr, batch=None):
    batch = S["batch"] if batch is None else batch
    count = pool["training_count"]
    p, m, diam = pool["p"][:count], pool["m"][:count], pool["diam"][:count]
    s, ids, _, uniform, _, gen = sample(p, m, diam, RECIPE, step, 1, seed, batch)
    pp, mm = p[ids], m[ids]
    children, y, solved = targets(target, s, pp, mm)
    neighbor = torch.multinomial(mm.float(), 1, generator=gen).squeeze(1)
    optimizer.zero_grad(set_to_none=True)
    sums = {}
    for first in range(0, batch, S["microbatch"]):
        end = min(first + S["microbatch"], batch)
        sl = slice(first, end)
        weight = (end - first) / batch
        metrics = point_metrics(
            net, s[sl], pp[sl], mm[sl], children[sl], y[sl], solved[sl], neighbor[sl]
        )
        loss = metrics["total"].mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at update {step}")
        (loss * weight).backward()
        for key, value in metrics.items():
            sums[key] = sums.get(key, 0.0) + float(value.detach().mean()) * weight
    norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(), S["grad_clip"], error_if_nonfinite=True
    )
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.step()
    with torch.no_grad():
        torch._foreach_lerp_(
            list(target.parameters()), list(net.parameters()), S["ema"]
        )
    sums.update(
        lr=lr, gradient_norm=float(norm), uniform_fraction=float(uniform.float().mean())
    )
    return sums


@torch.no_grad()
def evaluate_probe(net, target, pool, bank, previous_targets):
    net.eval()
    vectors = {}
    for first in range(0, len(bank["states"]), S["microbatch"]):
        sl = slice(first, first + S["microbatch"])
        s = bank["states"][sl]
        ids = bank["ids"][sl]
        p, m = pool["p"][ids], pool["m"][ids]
        children, y, solved = targets(target, s, p, m)
        metrics = point_metrics(net, s, p, m, children, y, solved, bank["neighbor"][sl])
        for key, value in metrics.items():
            vectors.setdefault(key, []).append(value.cpu())
    vectors = {key: torch.cat(value).numpy() for key, value in vectors.items()}
    assert all(np.isfinite(value).all() for value in vectors.values())
    result = {key: float(value.mean()) for key, value in vectors.items()}
    result["bellman_rmse"] = result["squared_residual"] ** 0.5
    result["per_set"] = {
        key: value.reshape(-1, S["probe_per_set"]).mean(1).tolist()
        for key, value in vectors.items()
        if key in ("total", "excess")
    }
    uniform = bank["uniform"].cpu().numpy()
    result["strata"] = {
        name: {key: float(value[mask].mean()) for key, value in vectors.items()}
        for name, mask in [("uniform", uniform), ("scrambles", ~uniform)]
    }
    result["relative_target_drift"] = (
        None
        if previous_targets is None
        else float(
            np.sqrt(np.mean((vectors["target"] - previous_targets) ** 2))
            / max(float(np.abs(vectors["target"]).mean()), 1.0)
        )
    )
    net.train()
    return result, vectors["target"]
