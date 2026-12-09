"""Multi-task value iteration over many move sets, and held-out evaluation.

Move sets are padded to MAX_MOVES slots with the identity; a mask marks the real moves.
Padding never counts as a move: it is excluded from Bellman targets and from the solver.

Variants of the value network (see ValueNet): state_only ignores the move set; move_conditioned reads the
moves through a set encoder (shared MLP per move, summed over real moves, so slot order does
not matter); successor_conditioned also shows the encoder what each move does to the current state.

Training (DeepCubeA-style approximate value iteration, all on the GPU):
  each step samples (move set, scramble) pairs, computes targets
      y(s) = 1 + min over real moves sigma of V_target(s o sigma, Sigma),   y(solved) = 0,
  and regresses V(s, Sigma) onto y. The target network is refreshed every `target_every` steps.
  Exact distances are never used for training, except in the diagnostic mode targets="exact",
  which regresses V onto exact BFS distances instead (an upper bound on what the network can fit).

Evaluation: the network alone solves (one-step greedy over real moves, no search, no
backtracking) fixed scrambles with exact BFS distances, on held-out and training move sets.
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from permutation_puzzles.move_sets import MAX_MOVES


@dataclass
class Config:
    variant: str = "move_conditioned"  # one of VARIANTS, or "relational" (permutation_puzzles.relnet.RelNet)
    n: int = 10
    steps: int = 30000
    batch: int = 4096
    lr: float = 5e-4
    target_every: int = 100
    hidden: int = 1024
    layers: int = 3
    move_dim: int = 256
    rel_dim: int = 128  # relational network: token width, layers, attention heads
    rel_layers: int = 4
    rel_heads: int = 4
    scramble_mult: float = (
        2.0  # scramble length uniform in [0, scramble_mult * diameter]
    )
    scramble_cap: int = 50
    scramble_inverse: bool = False  # scramble with inverse moves, so a d-step scramble is <= d moves from solved
    # (needed when the move set is not closed under inverses and n! is too big to cover)
    eval_every: int = 2500
    eval_sets: int = 40  # move sets per split used for evaluation during training
    seed: int = 0
    lr_decay: bool = False  # cosine decay of the learning rate to 10% over training
    weight_decay: float = 0.0  # > 0 switches Adam to AdamW
    amp: bool = False  # bf16 autocast for the Bellman targets (CUDA only)
    targets: str = "davi"  # "davi" (value iteration) or "exact" (diagnostic: regress onto BFS distances)
    loops: int = (
        4  # variant "looped": loops trained (loop k = Bellman backup of loop k-1)
    )
    loop_block: int = 2  # RelLayers per loop
    loop_sweep: str = "1,2,4,8,16"  # test-time loop counts evaluated at the end
    rank_weight: float = 0.0  # > 0 adds a ranking loss over each state's successors (needs targets="exact")
    rank_batch: int = 1024  # states per step that get the ranking loss
    rank_temp: float = 1.0  # softmin temperature over successor values
    note: str = ""  # free-text label for the run


VARIANTS = ["move_conditioned", "successor_conditioned", "state_only"]


class ValueNet(nn.Module):
    """V(s, Sigma). Variants differ only in how the move set is read:
    state_only   ignores it
    move_conditioned       sum over real moves g of phi(g): the moves on their own
    successor_conditioned  sum over real moves g of phi(g, s o g): each move together with what it does
               to the current state, so the network sees its one-move neighbourhood
    """

    def __init__(self, n: int, variant: str, hidden: int, layers: int, move_dim: int):
        super().__init__()
        assert variant in VARIANTS, variant
        self.n, self.variant = n, variant
        in_move = {"move_conditioned": n * n, "successor_conditioned": 2 * n * n}.get(
            variant
        )
        self.move_enc = (
            nn.Sequential(
                nn.Linear(in_move, 512), nn.ReLU(), nn.Linear(512, move_dim), nn.ReLU()
            )
            if in_move
            else None
        )
        dims = [n * n + (move_dim if in_move else 0)] + [hidden] * layers
        mods: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            mods += [nn.Linear(a, b), nn.ReLU()]
        mods.append(nn.Linear(dims[-1], 1))
        self.value = nn.Sequential(*mods)

    def forward(
        self, states: torch.Tensor, perms: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """states (B, n); perms (B, M, n) and mask (B, M): each state's own move set."""
        x = F.one_hot(states, self.n).flatten(1).float()
        if self.move_enc is not None:
            g = F.one_hot(perms, self.n).flatten(2).float()
            if self.variant == "successor_conditioned":
                g = torch.cat(
                    [
                        g,
                        F.one_hot(successors(states, perms), self.n).flatten(2).float(),
                    ],
                    dim=2,
                )
            e = (self.move_enc(g) * mask.unsqueeze(-1)).sum(1) / MAX_MOVES
            x = torch.cat([x, e], dim=1)
        return self.value(x).squeeze(-1)


def pad_sets(
    sets: list[list[list[int]]], n: int, device
) -> tuple[torch.Tensor, torch.Tensor]:
    """List of move sets -> (P, MAX_MOVES, n) perms padded with identity, (P, MAX_MOVES) mask."""
    M = max(
        [MAX_MOVES] + [len(s) for s in sets]
    )  # more than MAX_MOVES only for large test puzzles
    perms = np.tile(np.arange(n), (len(sets), M, 1))
    mask = np.zeros((len(sets), M), dtype=bool)
    for i, s in enumerate(sets):
        perms[i, : len(s)] = s
        mask[i, : len(s)] = True
    return torch.as_tensor(perms, device=device), torch.as_tensor(mask, device=device)


def successors(states: torch.Tensor, perms: torch.Tensor) -> torch.Tensor:
    """states (B, n), perms (B, M, n) -> (B, M, n) with succ[b, j] = states[b][perms[b, j]]."""
    B, M, n = perms.shape
    return torch.gather(states.unsqueeze(1).expand(B, M, n), 2, perms)


def scramble(
    perms: torch.Tensor, mask: torch.Tensor, lengths: torch.Tensor, gen: torch.Generator
) -> torch.Tensor:
    """Random walks from solved: sample b takes lengths[b] random real moves of its move set."""
    B, M, n = perms.shape
    s = torch.arange(n, device=perms.device).repeat(B, 1)
    for t in range(int(lengths.max())):
        j = torch.multinomial(mask.float(), 1, generator=gen).squeeze(1)
        nxt = torch.gather(s, 1, perms[torch.arange(B, device=s.device), j])
        s = torch.where((lengths > t).unsqueeze(1), nxt, s)
    return s


def _validate_scramble_move_sets(sets, n, log):
    """Walks of permutation moves stay in the reachable group without an S_n requirement."""


# A training sampler must declare its move-set precondition. Missing validators
# are errors, so a replacement sampler cannot silently bypass this contract.
scramble.validate_move_sets = _validate_scramble_move_sets


def value_of(
    net: ValueNet,
    states: torch.Tensor,
    perms: torch.Tensor,
    mask: torch.Tensor,
    chunk: int = 32768,
) -> torch.Tensor:
    """V for states, each with its own move set. Solved states are pinned to 0."""
    v = torch.cat(
        [
            net(states[i : i + chunk], perms[i : i + chunk], mask[i : i + chunk])
            for i in range(0, len(states), chunk)
        ]
    )
    solved = (states == torch.arange(states.shape[1], device=states.device)).all(1)
    return torch.where(solved, torch.zeros_like(v), v)


@torch.no_grad()
def looped_targets(target, s, perms, mask, y_first=None):
    """(B, K) targets for a looped net: loop 1 gets y_first (exact distances) or, without it,
    1 + min_g of the target's last loop; loop k > 1 gets 1 + min_g of the target's loop k-1 at s o g.
    Solved states get 0."""
    B, M, n = perms.shape
    K = target.loops
    succ = successors(s, perms)
    b, g = mask.nonzero(as_tuple=True)
    v = torch.full((B, M, K), float("inf"), device=s.device)
    v[b, g] = target(succ[b, g], perms[b], mask[b], all_loops=True).float()
    solved_succ = torch.zeros((B, M), dtype=torch.bool, device=s.device)
    solved_succ[b, g] = (succ[b, g] == torch.arange(n, device=s.device)).all(1)
    v = torch.where(solved_succ.unsqueeze(-1), torch.zeros_like(v), v)
    best = 1.0 + v.clamp(min=0).min(1).values  # (B, K): one-step backup of each loop
    y = torch.empty((B, K), device=s.device)
    y[:, 0] = y_first if y_first is not None else best[:, -1]
    y[:, 1:] = best[:, :-1]
    return torch.where(
        (s == torch.arange(n, device=s.device)).all(1, keepdim=True),
        torch.zeros_like(y),
        y,
    )


def rank_loss(net, s, perms, mask, tab, d, temp=1.0):
    """Cross-entropy that puts the softmin over successor values on the moves that lower the exact
    distance: -log sum_{g: d(s o g) < d(s)} p(g), p = softmax(-V(s o g) / temp) over real moves.
    tab: (B, n!) exact distance tables of each state's puzzle; d: (B,) exact distance of s."""
    from permutation_puzzles.exact_distances import rank_t

    keep = d > 0
    s, perms, mask, tab, d = s[keep], perms[keep], mask[keep], tab[keep], d[keep]
    B, M, n = perms.shape
    succ = successors(s, perms)
    b, g = mask.nonzero(as_tuple=True)
    logit = torch.full((B, M), float("-inf"), device=s.device)
    logit[b, g] = -value_of(net, succ[b, g], perms[b], mask[b]).float() / temp
    dsucc = torch.full((B, M), 1e9, device=s.device)
    dsucc[b, g] = tab[b, rank_t(succ[b, g])].float()
    good = torch.where(
        dsucc < d.unsqueeze(1), logit, torch.full_like(logit, float("-inf"))
    )
    return (torch.logsumexp(logit, 1) - torch.logsumexp(good, 1)).mean()


@torch.no_grad()
def greedy_solve(
    net: ValueNet,
    states: torch.Tensor,
    perms: torch.Tensor,
    mask: torch.Tensor,
    max_steps: torch.Tensor,
    value_chunk: int = 32768,
    check_stop=None,
) -> torch.Tensor:
    """The network alone solves each state with its own move set. Returns steps used, or -1."""
    B, M, n = perms.shape
    goal = torch.arange(n, device=states.device)
    s, steps = states.clone(), torch.full((B,), -1, device=states.device)
    steps[(s == goal).all(1)] = 0
    for t in range(1, int(max_steps.max()) + 1):
        if check_stop is not None:
            check_stop()
        active = (steps < 0) & (t <= max_steps)
        if not active.any():
            break
        idx = active.nonzero().squeeze(1)  # only states still being solved
        succ, v = successor_values(
            net, s[idx], perms[idx], mask[idx], value_chunk=value_chunk
        )
        s[idx] = succ[torch.arange(len(idx), device=s.device), v.argmin(1)]
        steps[idx[(s[idx] == goal).all(1)]] = t
    return steps


def evaluate(
    net: ValueNet,
    sets: list[dict],
    device,
    max_d: int = 7,
    chunk: int = 16384,
    value_chunk: int = 32768,
    check_stop=None,
) -> list[dict]:
    """Solve each set's fixed scrambles, all sets batched together on the GPU.
    Headline: solve rate averaged over distances 1..max_d (each distance counts equally)."""
    if not sets:
        return []
    net.eval()
    n = ms_n(sets[0])
    states = np.concatenate([np.asarray(ms["analysis"]["eval_states"]) for ms in sets])
    owner = np.concatenate(
        [np.full(len(ms["analysis"]["eval_dist"]), i) for i, ms in enumerate(sets)]
    )
    set_perms, set_mask = pad_sets([ms["perms"] for ms in sets], n, device)
    caps = torch.as_tensor(
        [3 * ms["analysis"]["diameter"] for ms in sets], device=device
    )
    steps = np.empty(len(states), dtype=np.int64)
    for i in range(0, len(states), chunk):
        o = torch.as_tensor(owner[i : i + chunk], device=device)
        st = torch.as_tensor(states[i : i + chunk], device=device)
        steps[i : i + chunk] = (
            greedy_solve(
                net,
                st,
                set_perms[o],
                set_mask[o],
                caps[o],
                value_chunk=value_chunk,
                check_stop=check_stop,
            )
            .cpu()
            .numpy()
        )
    out = []
    for i, ms in enumerate(sets):
        a = ms["analysis"]
        st, d, uni = (
            steps[owner == i],
            np.array(a["eval_dist"]),
            np.array(a["eval_uniform"]).astype(bool),
        )
        ok = st >= 0
        # distances a puzzle doesn't have (small diameter) are skipped, not counted as 0
        by_d = [
            float(ok[~uni & (d == k)].mean()) if (~uni & (d == k)).any() else None
            for k in range(1, max_d + 1)
        ]
        good = ok & (d > 0)
        out.append(
            {
                "id": ms["id"],
                "family": ms["family"],
                "moves": len(ms["perms"]),
                "diameter": a["diameter"],
                "solve_by_d": by_d,
                "solve_rate": float(np.mean([x for x in by_d if x is not None])),
                "uniform_solve_rate": float(ok[uni].mean()),
                "length_ratio": float((st[good] / d[good]).mean())
                if good.any()
                else None,
            }
        )
    net.train()
    return out


def ms_n(ms: dict) -> int:
    return len(ms["perms"][0])


def _summary(rows: list[dict]) -> dict:
    return {
        "solve_rate": float(np.mean([r["solve_rate"] for r in rows])),
        "uniform_solve_rate": float(np.mean([r["uniform_solve_rate"] for r in rows])),
    }


@torch.no_grad()
def successor_values(
    net: nn.Module,
    s: torch.Tensor,
    perms: torch.Tensor,
    mask: torch.Tensor,
    value_chunk: int = 32768,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Successors s o g (B, M, n) and V(s o g) (B, M) for every real move g; padding slots get inf
    and are never evaluated."""
    succ = successors(s, perms)
    b, g = mask.nonzero(as_tuple=True)
    v = torch.full(mask.shape, float("inf"), device=s.device)
    v[b, g] = value_of(net, succ[b, g], perms[b], mask[b], chunk=value_chunk).float()
    return succ, v


@torch.no_grad()
def bellman_targets(
    target: ValueNet,
    s: torch.Tensor,
    perms: torch.Tensor,
    mask: torch.Tensor,
    value_chunk: int = 32768,
) -> torch.Tensor:
    """y(s) = 1 + min over real moves g of V_target(s o g), y(solved) = 0."""
    n = perms.shape[2]
    _, v = successor_values(target, s, perms, mask, value_chunk=value_chunk)
    y = 1.0 + v.clamp(min=0).min(1).values
    return torch.where(
        (s == torch.arange(n, device=s.device)).all(1), torch.zeros_like(y), y
    )


def make_net(cfg: Config) -> nn.Module:
    if cfg.variant == "relational":
        from permutation_puzzles.relnet import RelNet

        return RelNet(cfg.rel_dim, cfg.rel_layers, cfg.rel_heads)
    if cfg.variant == "looped":
        from permutation_puzzles.relnet import LoopRelNet

        return LoopRelNet(cfg.rel_dim, cfg.loop_block, cfg.rel_heads, loops=cfg.loops)
    return ValueNet(cfg.n, cfg.variant, cfg.hidden, cfg.layers, cfg.move_dim)


def train(
    cfg: Config,
    train_sets: list[dict],
    test_sets: list[dict],
    device=None,
    log=print,
    tables=None,
    *,
    checkpoint=None,
    eval_chunk: int = 16384,
    value_chunk: int = 32768,
) -> dict:
    """Train on `train_sets` (each with "perms" and "analysis"), evaluate on both splits.
    Only training sets whose analysis has fixed evaluation scrambles are used to measure seen-set
    performance. targets="exact" needs `tables`: (len(train_sets), n!) exact distances.
    The active sampler validates its move-set precondition before model creation or updates."""
    scramble.validate_move_sets(train_sets, cfg.n, log)
    device = device or torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n

    perms_all, mask_all = pad_sets([s["perms"] for s in train_sets], n, device)
    scr_max = torch.as_tensor(
        [
            min(cfg.scramble_cap, round(cfg.scramble_mult * s["analysis"]["diameter"]))
            for s in train_sets
        ],
        device=device,
    )
    analyzed = [s for s in train_sets if "eval_states" in s["analysis"]]
    eval_train = [
        analyzed[i]
        for i in rng.choice(
            len(analyzed), size=min(cfg.eval_sets, len(analyzed)), replace=False
        )
    ]
    if cfg.targets == "exact":
        assert tables is not None and len(tables) == len(train_sets)
        from permutation_puzzles.exact_distances import rank_t

        tables = tables.to(device)
    eval_test = test_sets[: cfg.eval_sets]

    net = make_net(cfg).to(device)
    opt = (
        torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        if cfg.weight_decay > 0
        else torch.optim.Adam(net.parameters(), lr=cfg.lr)
    )
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=cfg.steps, eta_min=0.1 * cfg.lr
        )
        if cfg.lr_decay
        else None
    )
    target = copy.deepcopy(net).eval()
    history, losses, t0 = [], [], time.time()
    start_step, previous_seconds = 0, 0.0
    if checkpoint is not None:
        saved = checkpoint.load(asdict(cfg))
        if saved is not None:
            net.load_state_dict(saved["net"])
            target.load_state_dict(saved["target"])
            opt.load_state_dict(saved["optimizer"])
            if sched is not None:
                sched.load_state_dict(saved["scheduler"])
            start_step, previous_seconds = saved["next_step"], saved["seconds"]
            history, losses = saved["history"], saved["losses"]
            checkpoint.restore_rng(saved, gen, rng)
            log(f"Resumed after {start_step} optimizer updates")

    def save(step):
        if checkpoint is not None:
            checkpoint.save(
                {
                    "config": asdict(cfg),
                    "next_step": step,
                    "net": net.state_dict(),
                    "target": target.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict() if sched is not None else None,
                    "history": history,
                    "losses": losses,
                    "seconds": previous_seconds + time.time() - t0,
                },
                gen,
                rng,
            )
            log(f"Checkpoint saved after {step} optimizer updates")

    def run_eval(sets, step, split):
        kwargs = {"chunk": eval_chunk, "value_chunk": value_chunk}
        if checkpoint is None:
            return evaluate(net, sets, device, **kwargs)
        return checkpoint.evaluate(net, sets, device, (step, split), **kwargs)

    for step in range(start_step, cfg.steps + 1):
        eval_due = step % cfg.eval_every == 0 or step == cfg.steps
        if checkpoint is not None:
            if (
                step % checkpoint.every_steps == 0
                or eval_due
                or checkpoint.stop.requested
            ):
                save(step)
            checkpoint.stop.check()
        if eval_due and (not history or history[-1]["step"] != step):
            row = {
                "step": step,
                "time": previous_seconds + time.time() - t0,
                "loss": float(np.mean(losses)) if losses else None,
                "train_sets": _summary(run_eval(eval_train, step, "train")),
                "test_sets": _summary(run_eval(eval_test, step, "test")),
            }
            history.append(row)
            losses = []
            log(
                f"step {step:6d} | {row['time']:6.0f}s | loss {row['loss'] if row['loss'] is None else round(row['loss'], 4)} | "
                f"seen sets {100 * row['train_sets']['solve_rate']:5.1f}% | unseen sets {100 * row['test_sets']['solve_rate']:5.1f}%"
            )
            save(step)
        if step == cfg.steps:
            break
        if step % cfg.target_every == 0:
            target = copy.deepcopy(net).eval()

        p = torch.randint(len(train_sets), (cfg.batch,), device=device, generator=gen)
        perms, mask = perms_all[p], mask_all[p]
        lengths = (
            torch.rand(cfg.batch, device=device, generator=gen) * (scr_max[p] + 1)
        ).long()
        s = scramble(
            torch.argsort(perms, -1) if cfg.scramble_inverse else perms,
            mask,
            lengths,
            gen,
        )
        if cfg.variant == "looped":
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=cfg.amp and device.type == "cuda"
            ):
                y = looped_targets(
                    target,
                    s,
                    perms,
                    mask,
                    tables[p, rank_t(s)].float() if cfg.targets == "exact" else None,
                )
            loss = F.mse_loss(net(s, perms, mask, all_loops=True), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            losses.append(loss.item())
            continue
        if cfg.targets == "exact":
            y = tables[p, rank_t(s)].float()
        else:
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=cfg.amp and device.type == "cuda"
            ):
                y = bellman_targets(target, s, perms, mask, value_chunk=value_chunk)
        loss = F.mse_loss(net(s, perms, mask), y)
        if cfg.rank_weight > 0:
            loss = loss + cfg.rank_weight * rank_loss(
                net,
                s[: cfg.rank_batch],
                perms[: cfg.rank_batch],
                mask[: cfg.rank_batch],
                tables[p[: cfg.rank_batch]],
                y[: cfg.rank_batch],
                cfg.rank_temp,
            )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
        losses.append(loss.item())

    final = {
        "train_sets": run_eval(analyzed[:200], cfg.steps, "final_train"),
        "test_sets": run_eval(test_sets, cfg.steps, "final_test"),
    }
    if cfg.variant == "looped":
        final["loop_sweep"] = {}
        for L in [int(x) for x in cfg.loop_sweep.split(",")]:
            net.loops = L
            final["loop_sweep"][str(L)] = run_eval(test_sets, cfg.steps, f"loop_{L}")
            log(
                f"test-time loops {L:2d}: unseen d1-7 {100 * np.mean([x['solve_rate'] for x in final['loop_sweep'][str(L)]]):5.1f}% | "
                f"random {100 * np.mean([x['uniform_solve_rate'] for x in final['loop_sweep'][str(L)]]):5.1f}%"
            )
        net.loops = cfg.loops
    return {
        "config": asdict(cfg),
        "device": str(device),
        "seconds": previous_seconds + time.time() - t0,
        "history": history,
        "final": final,
        "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
    }
