"""Reuse certified puzzles; keep stopping, training and final search sets disjoint."""

import json
import shutil
import numpy as np
import torch
from permutation_puzzles.checkpoint import atomic_save, load_checkpoint
from permutation_puzzles.sampling import walk
from permutation_puzzles.data import pool as certified_pool, load_json, verify
from permutation_puzzles.inverse_moves import inverse_closed
from permutation_puzzles.value_iteration import pad_sets
from permutation_puzzles.move_sets import est_diameter
from permutation_puzzles.uniform_sampling import (
    uniform_permutations,
    validate_uniform_move_sets,
)
from permutation_puzzles.scaling.config import ROOT, DATA, REPORT, SETTINGS as S
from permutation_puzzles.scaling.common import digest, save_json


def canonical(raw):
    return tuple(sorted(set(map(tuple, inverse_closed(raw)))))


def probe(p, m, diam, ids, seed):
    gen = torch.Generator(device=p.device).manual_seed(seed)
    owners = torch.as_tensor(ids, device=p.device).repeat_interleave(S["probe_per_set"])
    cap = (2 * diam[owners]).clamp(max=50)
    lengths = (
        torch.rand(len(owners), device=p.device, generator=gen) * (cap + 1)
    ).long()
    states = walk(p[owners], m[owners], lengths, gen, False)
    uniform = (
        torch.arange(len(owners), device=p.device) % S["probe_per_set"]
        < S["probe_per_set"] // 2
    )
    states[uniform] = uniform_permutations(int(uniform.sum()), 16, p.device, gen)
    neighbor = torch.multinomial(m[owners].float(), 1, generator=gen).squeeze(1)
    return {
        key: value.cpu()
        for key, value in dict(
            states=states,
            ids=owners,
            uniform=uniform,
            neighbor=neighbor,
            lengths=lengths,
        ).items()
    }


def prepare():
    path = DATA / "prepared/pool.pt"
    manifest_path = DATA / "prepared/manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        assert digest(path) == manifest["pool_tensor_sha256"]
        for key, name in [
            ("original_pool_sha256", "n16_moves"),
            ("development_sha256", "scaling_validation"),
            ("locked_sha256", "scaling_test"),
        ]:
            assert digest(ROOT / f"datasets/{name}.json.gz") == manifest[key], (
                "Prepared scaling inputs changed"
            )
        return manifest
    DATA.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(DATA).free / 2**30
    assert free > S["minimum_free_data_gib"], f"Only {free:.2f} GiB free in data volume"
    raw = certified_pool(16)
    development = ROOT / "datasets/scaling_validation.json.gz"
    locked = ROOT / "datasets/scaling_test.json.gz"
    banks = {
        name: load_json(file)
        for name, file in [("development", development), ("locked", locked)]
    }
    manifest = load_json(ROOT / "datasets/manifest.json")
    for file in (development, locked):
        assert digest(file) == manifest[file.name]
    assert all(b["full_symmetric_group"] for b in banks.values())
    assert (
        len(banks["development"]["raw"]) == S["probe_sets"]
        and len(banks["locked"]["raw"]) == 100
    )
    original = {canonical(x) for x in raw}
    assert len(original) == 20100
    dev = {canonical(x) for x in banks["development"]["raw"]}
    lock = {canonical(x) for x in banks["locked"]["raw"]}
    assert (
        len(dev) == 20
        and len(lock) == 100
        and original.isdisjoint(dev | lock)
        and dev.isdisjoint(lock)
    )
    fresh = banks["development"]["raw"] + banks["locked"]["raw"]
    validate_uniform_move_sets([dict(perms=inverse_closed(x)) for x in fresh], 16)
    all_raw = raw + fresh
    p, m = pad_sets([inverse_closed(x) for x in all_raw], 16, "cuda")
    diam = torch.tensor([est_diameter(16, len(x)) for x in all_raw], device="cuda")
    # Fixed, action-count-stratified training-puzzle diagnostic; not the stop bank.
    gen = np.random.default_rng(S["probe_seed"])
    groups = []
    sizes = m[:20100].sum(1).cpu().numpy()
    for size in sorted(set(sizes[100:])):
        choices = (np.flatnonzero(sizes[100:] == size) + 100).tolist()
        gen.shuffle(choices)
        groups.append(choices)
    selected = []
    while len(selected) < S["probe_sets"]:
        for group in groups:
            if group and len(selected) < S["probe_sets"]:
                selected.append(group.pop())
    train_probe = probe(p, m, diam, selected, S["probe_seed"])
    val_ids = list(range(20100, 20120))
    validation_probe = probe(p, m, diam, val_ids, S["probe_seed"] + 1)
    payload = dict(
        p=p.cpu(),
        m=m.cpu(),
        diam=diam.cpu(),
        raw=all_raw,
        training_count=20100,
        train_probe=train_probe,
        validation_probe=validation_probe,
        development_ids=val_ids,
        locked_ids=list(range(20120, 20220)),
        development_starts=banks["development"]["starts"],
        locked_starts=banks["locked"]["starts"],
    )
    atomic_save(payload, path)
    manifest = dict(
        pool_tensor_sha256=digest(path),
        development_sha256=digest(development),
        locked_sha256=digest(locked),
        original_certificate_sets=len(raw),
        original_pool_sha256=digest(ROOT / "datasets/n16_moves.json.gz"),
        training_ids=[100, 20099],
        train_probe_ids=selected,
        validation_ids=val_ids,
        locked_ids=payload["locked_ids"],
        validation_states=len(validation_probe["states"]),
        source_banks=dict(
            development=str(development.relative_to(ROOT)),
            locked=str(locked.relative_to(ROOT)),
        ),
        fresh_full_s16_verified=True,
        canonical_disjoint=True,
        data_free_gib=free,
    )
    save_json(manifest_path, manifest)
    save_json(REPORT / "data_manifest.json", manifest)
    print(
        f"Prepared fixed train/validation probes and separate locked search bank; {free:.2f} GiB free.",
        flush=True,
    )
    return manifest


def load_pool():
    obj = load_checkpoint(DATA / "prepared/pool.pt")
    for key in ("p", "m", "diam"):
        obj[key] = obj[key].cuda()
    for key in ("train_probe", "validation_probe"):
        obj[key] = {k: v.cuda() for k, v in obj[key].items()}
    assert obj["training_count"] == 20100
    return obj
