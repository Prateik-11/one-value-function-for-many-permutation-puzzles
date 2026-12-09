import torch
from permutation_puzzles.settings import SETTINGS
from permutation_puzzles.uniform_sampling import uniform_permutations


def curriculum(step, total, kind):
    fraction = step / total
    uniform = 0.5
    cap_fraction = 1.0
    alpha = 1.0
    if kind == "wavefront":
        cap_fraction = min(fraction / 0.4, 1.0)
        uniform = 0.5 * min(max((fraction - 0.1) / 0.4, 0.0), 1.0)
    elif kind == "diffusion":
        uniform = 0.0 if fraction < 0.125 else 0.5
        alpha = min(max((fraction - 0.125) / 0.125, 0.0), 1.0)
    return uniform, cap_fraction, alpha


def walk(p, m, lengths, gen, nonbacktracking):
    b, _, n = p.shape
    rows = torch.arange(b, device=p.device)
    s = torch.arange(n, device=p.device).repeat(b, 1)
    previous_inverse = torch.full((b, n), -1, device=p.device, dtype=torch.long)
    for t in range(int(lengths.max())):
        allowed = m & (
            ~(p == previous_inverse[:, None]).all(-1) if nonbacktracking else True
        )
        assert allowed.any(1).all()
        action = torch.multinomial(allowed.float(), 1, generator=gen).squeeze(1)
        move = p[rows, action]
        s = torch.where((lengths > t)[:, None], s.gather(1, move), s)
        previous_inverse = move.argsort(-1)
    return s


def sample(p, m, diam, config, step, total, seed, batch):
    # A fresh step-addressed stream makes loss/auxiliary draws unable to alter subsequent batches.
    gen = torch.Generator(device=p.device).manual_seed(1000003 * seed + step + 1729)
    eligible = torch.arange(SETTINGS["pool_test"], len(p), device=p.device)
    if config["curriculum"] == "diameter" and step < total * 0.25:
        eligible = eligible[
            diam[SETTINGS["pool_test"] :]
            <= diam[SETTINGS["pool_test"] :].float().median()
        ]
    ids = eligible[
        torch.randint(len(eligible), (batch,), device=p.device, generator=gen)
    ]
    cap = (diam[ids] * SETTINGS["scramble_mult"]).clamp(max=SETTINGS["scramble_cap"])
    uniform, fraction, alpha = curriculum(step, total, config["curriculum"])
    if config["curriculum"] == "none":
        uniform = config["uniform_fraction"]
    if config["curriculum"] == "wavefront":
        cap = (4 + (cap - 4) * fraction).floor().long().clamp(min=4)
    lengths = (torch.rand(batch, device=p.device, generator=gen) * (cap + 1)).long()
    pp, mm = p[ids], m[ids]
    s = walk(
        pp.argsort(-1) if config["directed"] else pp,
        mm,
        lengths,
        gen,
        config["nonbacktracking"],
    )
    is_uniform = torch.zeros(batch, dtype=torch.bool, device=p.device)
    selected = torch.randperm(batch, device=p.device, generator=gen)[
        : round(batch * uniform)
    ]
    is_uniform[selected] = True
    s[selected] = uniform_permutations(
        len(selected), s.shape[1], p.device, generator=gen
    )
    return s, ids, lengths, is_uniform, alpha, gen


@torch.no_grad()
def pair_bound(s, p, m):
    """Max exact ordered-pair relaxed distance; admissible for the full puzzle."""
    from permutation_puzzles.fourier import ProductionBank
    from permutation_puzzles.operator_features import unique_move_sets

    pu, mu, inv = unique_move_sets(p, m)
    n = s.shape[1]
    positions = s.argsort(-1)
    goal = torch.arange(n, device=s.device)
    dst = (goal[:, None] * n + goal[None, :]).reshape(-1)
    src = (positions[:, :, None] * n + positions[:, None, :]).reshape(len(s), -1)
    off = (~torch.eye(n, dtype=torch.bool, device=s.device)).reshape(-1)
    bound = torch.empty(len(s), device=s.device)
    bank = ProductionBank((1,), 2, False, True)
    for start in range(0, len(pu), 64):
        rows = ((inv >= start) & (inv < start + 64)).nonzero().squeeze(1)
        tb = bank(pu[start : start + 64], mu[start : start + 64])
        v = tb.d2[inv[rows, None] - start, dst[None], src[rows]]
        bound[rows] = v[:, off].amax(-1).float()
    return bound


@torch.no_grad()
def bound_from_tables(s, d2, ids):
    n = s.shape[1]
    positions = s.argsort(-1)
    goal = torch.arange(n, device=s.device)
    dst = (goal[:, None] * n + goal[None, :]).reshape(-1)
    src = (positions[:, :, None] * n + positions[:, None, :]).reshape(len(s), -1)
    off = (~torch.eye(n, dtype=torch.bool, device=s.device)).reshape(-1)
    return d2[ids[:, None], dst[None], src][:, off].amax(-1).float()
