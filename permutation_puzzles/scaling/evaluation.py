"""Fixed historical and independent locked search; resumable case groups."""

import json
import time
import numpy as np
import torch
from permutation_puzzles.search import beam_search
from permutation_puzzles.scaling.config import SETTINGS as S
from permutation_puzzles.scaling.common import save_json


@torch.no_grad()
def search(net, pool, folder, bank, stop, widths):
    folder.mkdir(parents=True, exist_ok=True)
    if bank == "historical":
        ids = list(range(100))
        gen = np.random.default_rng(0)
        starts = np.stack([gen.permutation(16) for _ in range(1000)])
    else:
        assert bank in ("development", "locked")
        ids = pool[f"{bank}_ids"]
        starts = np.asarray(pool[f"{bank}_starts"]).reshape(-1, 16)
    states = torch.as_tensor(starts, device="cuda")
    owners = torch.as_tensor(ids, device="cuda").repeat_interleave(10)
    assert len(states) == len(owners)
    result = {}
    net.eval()
    for width in widths:
        path = folder / f"{bank}_beam_{width}.json"
        record = (
            json.loads(path.read_text())
            if path.exists()
            else dict(lengths=[], nodes=[], seconds=0.0)
        )
        batch = max(1, 8000 // width)
        for first in range(len(record["lengths"]), len(states), batch):
            stop.check()
            sl = slice(first, first + batch)
            began = time.monotonic()
            length, nodes = beam_search(
                net,
                states[sl],
                pool["p"][owners[sl]],
                pool["m"][owners[sl]],
                width,
                S["depth_cap"],
                chunk=S["value_chunk"],
                check_stop=stop.check,
            )
            record["lengths"] += length.tolist()
            record["nodes"] += nodes.tolist()
            record["seconds"] += time.monotonic() - began
            save_json(path, record)
        lengths = np.asarray(record["lengths"])
        ok = lengths >= 0
        result[str(width)] = dict(
            count=len(states),
            solved=int(ok.sum()),
            solve_rate=float(ok.mean()),
            mean_length=float(lengths[ok].mean()) if ok.any() else None,
            seconds=record["seconds"],
            lengths=record["lengths"],
        )
    net.train()
    save_json(folder / f"{bank}_summary.json", result)
    return result
