"""Exact paper inputs; certify reachability before uniform training or evaluation."""

import gzip, json
from pathlib import Path
from .io import ROOT, DATA, digest, save_json
from .uniform_sampling import validate_uniform_move_sets


def load_json(path):
    path = Path(path)
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return json.load(f)


def verify(path, sets, n):
    checksum = digest(path)
    certificate = DATA / "certificates" / f"{checksum}-{len(sets)}.json"
    if certificate.exists():
        c = load_json(certificate)
        assert c == dict(
            sha256=checksum, n=n, count=len(sets), full_symmetric_group=True
        )
    else:
        validate_uniform_move_sets([dict(perms=p) for p in sets], n)
        save_json(
            certificate,
            dict(sha256=checksum, n=n, count=len(sets), full_symmetric_group=True),
        )


def pool(n, limit=None):
    path = ROOT / f"datasets/n{n}_moves.json.gz"
    raw = load_json(path)
    assert digest(path) == load_json(ROOT / "datasets/manifest.json")[path.name]
    if limit is not None:
        assert 0 < limit <= len(raw) - 100, (
            "Training-set count exceeds the bundled pool"
        )
        raw = raw[: 100 + limit]
    verify(path, raw, n)
    return raw


def cohort(name):
    path = ROOT / f"datasets/{name}.json.gz"
    r = load_json(path)
    assert digest(path) == load_json(ROOT / "datasets/manifest.json")[path.name]
    verify(path, r["sets"], len(r["sets"][0][0]))
    assert len(r["starts"]) == len(r["sets"]) * r["per_set"]
    return r
