"""Training-only search replay with verified solution upper bounds."""

import time
import torch
from permutation_puzzles.settings import SETTINGS
from permutation_puzzles.uniform_sampling import uniform_permutations
from permutation_puzzles.value_iteration import value_of
from permutation_puzzles.search import state_hash


def replay_sample(p, m, diam, config, step, total, seed, batch):
    from .sampling import sample

    states, ids, lengths, uniform, alpha, gen = sample(
        p, m, diam, config, step, total, seed, batch
    )
    if step >= SETTINGS["replay_start"]:
        missing = batch // 2 - int(uniform.sum())
        assert missing >= 0
        candidates = (~uniform).nonzero().flatten()
        rows = candidates[
            torch.randperm(len(candidates), device=p.device, generator=gen)[:missing]
        ]
        states[rows] = uniform_permutations(
            len(rows), p.shape[-1], p.device, generator=gen
        )
        uniform[rows] = True
    return states, ids, lengths, uniform, alpha, gen


@torch.no_grad()
def trajectories(net, starts, p, m, width, depth, stop):
    count, _, n = p.shape
    device = p.device
    goal = torch.arange(n, device=device)
    beam = starts[:, None]
    alive = torch.ones((count, 1), dtype=torch.bool, device=device)
    done = (starts == goal).all(1)
    histories = [beam]
    parents = []
    solved = []
    for i in done.nonzero().flatten().tolist():
        solved.append((i, [starts[i]]))
    for layer in range(1, depth + 1):
        stop.check()
        if done.all():
            break
        k = beam.shape[1]
        moves = p.shape[1]
        succ = (
            beam[:, :, None]
            .expand(count, k, moves, n)
            .gather(3, p[:, None].expand(count, k, moves, n))
        )
        valid = alive[:, :, None] & m[:, None] & ~done[:, None, None]
        hits = (succ == goal).all(-1) & valid
        for i in hits.flatten(1).any(1).nonzero().flatten().tolist():
            flat = int(hits[i].flatten().nonzero()[0])
            parent = flat // moves
            path = [goal.clone()]
            for h in range(layer - 1, -1, -1):
                path.append(histories[h][i, parent].clone())
                if h:
                    parent = int(parents[h - 1][i, parent])
            path.reverse()
            trace = torch.stack(path)
            next_states = (
                trace[:-1, None]
                .expand(len(trace) - 1, moves, n)
                .gather(2, p[i].expand(len(trace) - 1, moves, n))
            )
            assert ((next_states == trace[1:, None]).all(-1) & m[i]).any(-1).all(), (
                "Invalid replay solution path"
            )
            solved.append((i, path))
            done[i] = True
        valid &= ~done[:, None, None]
        if not valid.any():
            break
        flat = succ.reshape(count, k * moves, n)
        valid = valid.reshape(count, k * moves)
        scores = torch.full(valid.shape, torch.inf, device=device)
        bi, ci = valid.nonzero(as_tuple=True)
        scores[bi, ci] = value_of(
            net, flat[bi, ci], p[bi], m[bi], chunk=SETTINGS["value_chunk"]
        ).float()
        hashes = state_hash(flat).masked_fill(~valid, torch.iinfo(torch.int64).min)
        hs, order = hashes.sort(1)
        dups = torch.zeros_like(valid)
        dups.scatter_(
            1, order[:, 1:], (hs[:, 1:] == hs[:, :-1]) & valid.gather(1, order[:, 1:])
        )
        scores.masked_fill_(dups, torch.inf)
        values, index = scores.topk(min(width, k * moves), dim=1, largest=False)
        beam = flat.gather(1, index[:, :, None].expand(-1, -1, n))
        alive = values.isfinite()
        parents.append(index // moves)
        histories.append(beam)
    failed = []
    for i in (~done).nonzero().flatten().tolist():
        candidates = torch.cat([h[i] for h in histories[-16:]])
        # Deterministic spread over the last 16 layers, bounded to preserve hundreds of move sets.
        positions = torch.linspace(
            0, len(candidates) - 1, min(64, len(candidates)), device=device
        ).long()
        failed.append((i, candidates[positions]))
    return solved, failed


class Replay:
    def __init__(self, n):
        self.s = torch.empty((0, n), dtype=torch.long, device="cuda")
        self.ids = torch.empty(0, dtype=torch.long, device="cuda")
        self.upper = torch.empty(0, device="cuda")
        self.refreshed_at = -1
        self.log = []

    def __len__(self):
        return len(self.ids)

    def draw(self, count, gen):
        choice = torch.randint(len(self), (count,), device=self.s.device, generator=gen)
        return self.s[choice], self.ids[choice], self.upper[choice]

    def state(self):
        return dict(
            states=self.s.cpu(),
            ids=self.ids.cpu(),
            upper=self.upper.cpu(),
            refreshed_at=self.refreshed_at,
            log=self.log,
        )

    def load(self, state):
        self.s = state["states"].cuda()
        self.ids = state["ids"].cuda()
        self.upper = state["upper"].cuda()
        self.refreshed_at = state["refreshed_at"]
        self.log = state["log"]

    @torch.no_grad()
    def refresh(self, net, p, m, step, seed, stop):
        began = time.monotonic()
        n = p.shape[-1]
        gen = torch.Generator(device=p.device).manual_seed(
            818181 + seed * 1000003 + step
        )
        rotation = (step - SETTINGS["replay_start"]) // SETTINGS["replay_every"]
        ids = 100 + (
            torch.arange(SETTINGS["replay_sets"], device=p.device)
            + rotation * SETTINGS["replay_sets"]
        ) % (len(p) - 100)
        ids = ids.repeat_interleave(SETTINGS["replay_starts"])
        starts = uniform_permutations(len(ids), n, p.device, generator=gen)
        state_parts = []
        id_parts = []
        upper_parts = []
        solved_count = 0
        failed_count = 0
        for first in range(0, len(ids), 32):
            selected = ids[first : first + 32]
            solutions, failed = trajectories(
                net,
                starts[first : first + 32],
                p[selected],
                m[selected],
                SETTINGS["replay_width"],
                SETTINGS["replay_depth"],
                stop,
            )
            solved_count += len(solutions)
            failed_count += len(failed)
            for index, path in solutions:
                state_parts.append(torch.stack(path))
                id_parts.append(selected[index].expand(len(path)))
                upper_parts.append(
                    torch.arange(len(path) - 1, -1, -1, device=p.device).float()
                )
            for index, states in failed:
                state_parts.append(states)
                id_parts.append(selected[index].expand(len(states)))
                upper_parts.append(
                    torch.full((len(states),), torch.inf, device=p.device)
                )
        assert state_parts and all(int(x.min()) >= 100 for x in id_parts)
        keep = SETTINGS["replay_capacity"]
        self.s = torch.cat([self.s, *state_parts])[-keep:]
        self.ids = torch.cat([self.ids, *id_parts])[-keep:]
        self.upper = torch.cat([self.upper, *upper_parts])[-keep:]
        self.refreshed_at = step
        row = dict(
            step=step,
            solved=solved_count,
            failed=failed_count,
            buffer=len(self),
            unique_training_sets=int(self.ids.unique().numel()),
            seconds=time.monotonic() - began,
        )
        self.log.append(row)
        print("Replay refresh: " + str(row), flush=True)
