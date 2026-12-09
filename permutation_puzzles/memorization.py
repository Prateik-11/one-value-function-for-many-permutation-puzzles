"""Fit recorded exact labels; measure generalization to fresh states and puzzles."""

import json
from types import SimpleNamespace
import numpy as np
import torch
from .io import ROOT, save_json, digest
from .data import load_json, verify
from .models import make_model
from .value_iteration import pad_sets, value_of, successor_values
from .exact_distances import rank_t, distance_tables
from .supplementary_checkpoint import Progress
from .checkpoint import atomic_save
from .uniform_sampling import uniform_permutations


@torch.no_grad()
def decisions(net, pool, states, ids):
    rows = []
    for first in range(0, len(states), 256):
        s = states[first : first + 256]
        i = ids[first : first + 256]
        m = pool.m[i]
        value = value_of(net, s, pool.p[i], m)
        succ, pred = successor_values(net, s, pool.p[i], m, 2048)
        true = pool.labels[i[:, None], rank_t(succ)].float()
        distance = pool.labels[i, rank_t(s)].float()
        error = torch.where(m, pred - true, 0.0)
        center = error.sum(1) / m.sum(1)
        centered = torch.where(m, error - center[:, None], 0.0)
        regret = true.gather(1, pred.argmin(1)[:, None]).squeeze(1) - true.masked_fill(
            ~m, torch.inf
        ).amin(1)
        for j in range(len(s)):
            rows.append(
                dict(
                    distance=float(distance[j]),
                    error=float(value[j] - distance[j]),
                    regret=float(regret[j]),
                    centered_mse=float(centered[j].square().sum() / m[j].sum()),
                )
            )
    result = {}
    for name, selected in [
        ("all", rows),
        ("1-4", [r for r in rows if 1 <= r["distance"] <= 4]),
        ("5-8", [r for r in rows if 5 <= r["distance"] <= 8]),
        ("9+", [r for r in rows if r["distance"] >= 9]),
    ]:
        if selected:
            result[name] = dict(
                count=len(selected),
                rmse=float(np.sqrt(np.mean([r["error"] ** 2 for r in selected]))),
                bias=float(np.mean([r["error"] for r in selected])),
                regret=float(np.mean([r["regret"] for r in selected])),
                step_accuracy=float(np.mean([r["regret"] == 0 for r in selected])),
                centered_successor_rms=float(
                    np.sqrt(np.mean([r["centered_mse"] for r in selected]))
                ),
            )
    return result


@torch.no_grad()
def metrics(net, pool, bank, device):
    states, ids, labels = [bank[k] for k in ("states", "ids", "labels")]
    total = 0.0
    for first in range(0, len(states), 512):
        sl = slice(first, first + 512)
        total += float(
            (net(states[sl], pool.p[ids[sl]], pool.m[ids[sl]]) - labels[sl])
            .square()
            .sum()
        )
    owners = bank["parent_ids"]
    gen = torch.Generator(device=device).manual_seed(771171)
    fresh = uniform_permutations(4096, 9, device, gen)
    unseen = torch.arange(20, device=device).repeat_interleave(205)[:4096]
    return dict(
        recorded_scalar_count=len(states),
        recorded_scalar_rmse=(total / len(states)) ** 0.5,
        recorded_parent_decisions=decisions(net, pool, bank["parents"], owners),
        fresh_same_sets=decisions(net, pool, fresh, owners),
        fresh_unseen_sets=decisions(net, pool, fresh, unseen),
    )


def run(config, output, device, stop):
    if (output / "results.json").exists():
        return
    path = ROOT / f"datasets/{config['pool']}.json.gz"
    assert digest(path) == load_json(ROOT / "datasets/manifest.json")[path.name]
    raw = load_json(path)
    verify(path, raw["sets"], 9)
    p, m = pad_sets(raw["sets"], 9, device)
    # The exact-distance benchmark pads to its largest real action count.
    count = max(map(len, raw["sets"]))
    p, m = p[:, :count], m[:, :count]
    labels = distance_tables(p, m, chunk=1)
    assert (labels >= 0).all()
    pool = SimpleNamespace(p=p, m=m, labels=labels)
    bank = {
        k: torch.tensor(raw[k], device=device)
        for k in ("states", "ids", "labels", "parents", "parent_ids")
    }
    bank["labels"] = bank["labels"].float()
    assert torch.equal(
        labels[bank["ids"], rank_t(bank["states"])].float(), bank["labels"]
    )
    c = json.loads((ROOT / "configs/n9_mse.json").read_text())
    torch.manual_seed(config["seed"])
    net = make_model(c).to(device)
    net.attach(p, m)
    optimizer = torch.optim.Adam(net.parameters(), lr=config["lr"])
    gen = torch.Generator(device=device)
    history = []
    progress = Progress(output / "latest.pt", stop)
    first = progress.restore(net, None, optimizer, gen, history)
    for step in range(first, config["updates"]):
        progress.boundary(step)
        gen.manual_seed(414141 + step + config["seed"] * 1000003)
        rows = torch.randint(
            len(bank["states"]), (config["batch"],), device=device, generator=gen
        )
        states, ids, y = [bank[k][rows] for k in ("states", "ids", "labels")]
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for start in range(0, len(rows), config["microbatch"]):
            sl = slice(start, start + config["microbatch"])
            pred = net(states[sl], p[ids[sl]], m[ids[sl]])
            loss = (pred - y[sl]).square().sum() / len(rows)
            if not torch.isfinite(loss):
                raise FloatingPointError(step)
            loss.backward()
            loss_sum += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(
            net.parameters(), torch.inf, error_if_nonfinite=True
        )
        optimizer.step()
        if (step + 1) % config["log_every"] == 0:
            row = dict(step=step + 1, mse=loss_sum)
            history.append(row)
            print(row, flush=True)
        if (step + 1) % config["probe_every"] == 0:
            save_json(
                output / f"probe.json",
                dict(step=step + 1, metrics=metrics(net, pool, bank, device)),
            )
    progress.boundary(config["updates"], final=True)
    atomic_save(dict(model=net.state_dict(), config=c), output / "model.pt")
    save_json(output / "results.json", metrics(net, pool, bank, device))
